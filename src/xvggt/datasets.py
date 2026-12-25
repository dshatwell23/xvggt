"""Read calibrated ground assets and replay fixed train-time and public evaluation examples."""

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL.JpegImagePlugin import JpegImageFile
import torch
from torch import Tensor

from .dataset_io import read_npz, retry_dataset_read
from .geometry import SquareSatelliteCrop
from .manifest import Episode
from .preprocessing import prepare_ground_with_mask


@dataclass(frozen=True)
class EvaluationSample:
    ground: Tensor  # [1,V,3,H,W] RGB in [0,1]
    satellite: Tensor  # [1,3,H,W] RGB in [0,1]
    world_to_camera_m: Tensor  # [1,V,3,4] ENU metres to camera metres
    world_points_m: Tensor  # [1,V,H,W,3] ENU metres
    depth_valid: Tensor  # [1,V,H,W], including valid resized image content
    annotated_camera_xy_m: Tensor  # [1,V,2] crop-centred east/north metres
    satellite_path: str  # Relative to the dataset root.


@dataclass(frozen=True)
class Frame:
    view_id: str
    rgb: Path
    depth: Path
    intrinsics: np.ndarray  # [3,3]
    camera_to_world: np.ndarray  # [3,4], ENU metres
    gps: np.ndarray  # [2], latitude, longitude


@dataclass(frozen=True)
class ViewSelection:
    frames: tuple[Frame, ...]
    satellite_path: Path
    source_wh: tuple[int, int]
    camera_source_xy: np.ndarray  # [V,2] native tile columns and rows
    native_gsd: float


@dataclass(frozen=True)
class GroundView:
    rgb: np.ndarray  # [H,W,3] uint8
    depth_m: np.ndarray  # [H,W] camera-Z metres
    intrinsics: np.ndarray  # [3,3], in final input pixels
    pose: np.ndarray  # [3,4] world to camera
    world_points_m: np.ndarray  # [H,W,3] ENU metres
    depth_valid: np.ndarray  # [H,W]
    content_valid: np.ndarray  # [H,W], true for pixels from the RGB raster
    non_sky: np.ndarray | None = None  # [H,W], v2 projected supervision only


@lru_cache(maxsize=8)
@retry_dataset_read
def _read_metadata(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _asset(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a dataset-relative asset path, got {relative!r}.")
    return root / path


def load_megadepth_selection(root: Path, scene_id: str, view_ids: tuple[str, ...]) -> ViewSelection:
    """Resolve an ordered MegaDepth view list and its native stitched-map geometry."""
    base = _asset(root / "processed", scene_id)
    frames = []
    for stem in view_ids:
        path = _asset(base, f"{stem}.npz")
        matrix, intrinsics, gps = read_npz(path, "cam2world", "intrinsics", "gps")
        matrix = np.asarray(matrix, dtype=np.float32)
        intrinsics = np.asarray(intrinsics, dtype=np.float32)
        gps = np.asarray(gps, dtype=np.float64)
        if matrix.shape != (4, 4) or intrinsics.shape != (3, 3) or gps.shape != (2,):
            raise ValueError(f"Malformed camera metadata in {path}.")
        frames.append(Frame(stem, _asset(base, f"{stem}.jpg"), _asset(base, f"{stem}.exr"), intrinsics, matrix[:3], gps))
    directory = _asset(root / "sat", scene_id)
    gps = np.stack([frame.gps for frame in frames])
    size, pixels, gsd = _read_megadepth_map(directory / "stitched_z20_latlon.npy", gps)
    return ViewSelection(tuple(frames), directory / "stitched_z20.jpg", size, pixels, gsd)


@retry_dataset_read
def _read_megadepth_map(path: Path, gps: np.ndarray) -> tuple[tuple[int, int], np.ndarray, float]:
    latlon = np.load(path, mmap_mode="r", allow_pickle=False)
    pixels, gsd = _megadepth_satellite_geometry(gps, latlon)
    height, width = latlon.shape[:2]
    return (width, height), pixels, gsd


def _megadepth_satellite_geometry(gps: np.ndarray, latlon: np.ndarray) -> tuple[np.ndarray, float]:
    """Map latitude/longitude to native pixels and measure the local source GSD."""
    if latlon.ndim != 3 or latlon.shape[-1] != 2 or min(latlon.shape[:2]) < 2:
        raise ValueError("Sat-MegaDepth latitude/longitude raster must have shape [H,W,2].")
    height, width = latlon.shape[:2]
    northwest, southeast = np.asarray([latlon[0, 0], latlon[-1, -1]], dtype=np.float64)
    if not np.isfinite(gps).all() or not (northwest[0] > southeast[0] and southeast[1] > northwest[1]):
        raise ValueError("Invalid GPS or Sat-MegaDepth north-up satellite bounds.")
    row_col = (gps - northwest) / (southeast - northwest) * np.asarray([height - 1, width - 1])
    pixels = row_col[:, ::-1].copy()
    mid = (pixels.min(axis=0) + pixels.max(axis=0)) / 2
    x, y = np.clip(np.rint(mid), 0, (width - 1, height - 1)).astype(int)
    left, right = max(0, x - 16), min(width - 1, x + 16)
    top, bottom = max(0, y - 16), min(height - 1, y + 16)
    east = _haversine(latlon[y, left], latlon[y, right]) / (right - left)
    north = _haversine(latlon[top, x], latlon[bottom, x]) / (bottom - top)
    gsd = max(east, north)
    if not np.isfinite(gsd) or gsd <= 0:
        raise ValueError("Could not estimate a positive Sat-MegaDepth satellite GSD.")
    return pixels, float(gsd)


def _haversine(first: np.ndarray, second: np.ndarray) -> float:
    a, b = np.radians(np.asarray([first, second], dtype=np.float64))
    dlat, dlon = b - a
    value = np.sin(dlat / 2) ** 2 + np.cos(a[0]) * np.cos(b[0]) * np.sin(dlon / 2) ** 2
    return float(2 * 6_371_008.8 * np.arcsin(np.sqrt(value)))


@retry_dataset_read
def read_native_satellite_crop(
    path: Path, source_wh: tuple[int, int], crop: SquareSatelliteCrop, *, stitched_jpeg: bool,
) -> np.ndarray:
    """Read the resolved RGB crop after verifying the source raster dimensions."""
    x, y = crop.origin_xy
    side = crop.native_side_px
    # Stitched JPEG headers are checked against the paired latitude/longitude raster before decoding.
    open_tile = JpegImageFile if stitched_jpeg else Image.open
    with open_tile(path) as image:
        if image.size != source_wh:
            raise ValueError(f"Satellite raster dimensions disagree with metadata for {path}.")
        width, height = source_wh
        if not (0 <= x < x + side <= width and 0 <= y < y + side <= height):
            raise ValueError(f"The crop window lies outside the native satellite tile {path}.")
        return np.asarray(image.crop((x, y, x + side, y + side)).convert("RGB"))


@retry_dataset_read
def _read_depth(path: Path) -> np.ndarray:
    exr = path.suffix.lower() == ".exr"
    if exr:
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    # OpenCV's imread hides filesystem errors behind the same result as corrupt data.
    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    raw = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED) if encoded.size else None
    if raw is None:
        raise ValueError(f"Could not decode depth {path}.")
    depth = raw[..., 0] if raw.ndim == 3 else raw
    depth = depth.astype(np.float32)
    if raw.dtype == np.uint16:
        depth /= 256.0
    depth[~np.isfinite(depth) | (depth <= 0)] = 0.0
    if exr:
        depth[depth > 1e9] = 0.0  # Sat-MegaDepth uses extreme values for missing geometry.
    return depth


@retry_dataset_read
def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


@retry_dataset_read
def _read_non_sky(path: Path) -> np.ndarray:
    """SkySeg stores sky as 255. Retain soft evidence until after resizing."""
    with Image.open(path) as image:
        return 1.0 - np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def load_ground_view(
    rgb_path: Path, depth_path: Path, intrinsics: np.ndarray, rotation: np.ndarray, centre: np.ndarray,
    target_hw: tuple[int, int], *, rng: np.random.Generator | None = None,
    horizontal_flip: bool = False, sky_path: Path | None = None,
) -> GroundView:
    """Read RGB/depth, apply calibrated image transforms, and unproject depth."""
    rgb = _read_rgb(rgb_path)
    rgb, depth, k, content, non_sky = prepare_ground_with_mask(
        rgb, _read_depth(depth_path), intrinsics, target_hw,
        rng=rng, horizontal_flip=horizontal_flip, non_sky=_read_non_sky(sky_path) if sky_path is not None else None,
    )
    if not np.isfinite(rotation).all() or not np.isfinite(centre).all():
        raise ValueError(f"Non-finite camera pose for {rgb_path}.")
    pose = np.concatenate((rotation.T, -(rotation.T @ centre[:, None])), axis=1)

    # Camera-Z depth back-projects to [H,W,3] points using the resized intrinsics.
    rows, cols = np.indices(depth.shape, dtype=np.float32)
    x = (cols - k[0, 2]) * depth / k[0, 0]
    y = (rows - k[1, 2]) * depth / k[1, 1]
    world_points = np.stack((x, y, depth), axis=-1) @ rotation.T + centre
    valid = (depth > 0) & content
    world_points[~valid] = 0.0
    return GroundView(rgb, depth, k, pose, world_points, valid, content, non_sky)


def _ground_view(rgb_path: Path, depth_path: Path, frame: dict, intrinsics, size: int) -> GroundView:
    return load_ground_view(
        rgb_path, depth_path, np.asarray(intrinsics, dtype=np.float32).reshape(3, 3),
        np.asarray(frame["R_c2w"], dtype=np.float32).reshape(3, 3),
        np.asarray(frame["t_c2w"], dtype=np.float32).reshape(3), (size, size),
    )


def _kitti_metadata(root: Path, episode: Episode):
    frames = _read_metadata(root / "sequences" / episode.split / f"{episode.scene_id}.json")["frame_data"]
    selected = [frames[int(index)] for index in episode.view_ids]
    if episode.satellite_source_index is None:
        raise ValueError("The fixed KITTI example needs a satellite source index.")
    source = frames[episode.satellite_source_index]
    records = [(frame, frame["K"], "raw/data/" + frame["rgb"], "depth/data_depth_annotated/" + frame["depth"])
               for frame in selected]
    return records, "sat/data/" + source["sat"], source, selected


def _metropolis_metadata(root: Path, episode: Episode):
    samples = _read_metadata(root / "metadata" / episode.split / f"{episode.scene_id}.json")["samples"]
    records, selected = [], []
    for view_id in episode.view_ids:
        index, orientation = view_id.split(":", maxsplit=1)
        sample = samples[int(index)]
        view = sample["extrinsics"][orientation]
        records.append((view, sample["K"], view["rgb"], view["depth"]))
        selected.append(sample)
    if episode.satellite_source_index is None:
        raise ValueError("The fixed Metropolis example needs a satellite source index.")
    source = samples[episode.satellite_source_index]["sat"]
    return records, source["path"], source, selected


def kitti_camera_pixels(source_gps, selected_gps, size_wh: tuple[int, int], gsd: float = 0.2) -> np.ndarray:
    """Project KITTI's native GPS positions onto a camera-centred north-up tile."""
    source_gps = np.asarray(source_gps, dtype=np.float64)[:2]
    delta = np.asarray(selected_gps, dtype=np.float64)[:, :2] - source_gps
    east = delta[:, 1] * np.cos(np.deg2rad(source_gps[0])) * 111_320.0
    south = -delta[:, 0] * 111_320.0
    return (np.asarray(size_wh, dtype=np.float64) - 1) / 2 + np.stack((east, south), axis=-1) / gsd


def _satellite_camera_pixels(episode: Episode, source: dict, selected: list[dict], size_wh: tuple[int, int]):
    """Return annotated native tile pixel centres in [column,row] order."""
    size = np.asarray(size_wh, dtype=np.float64)
    gsd = episode.crop.native_gsd_m_per_px
    if episode.dataset == "satkitti":
        return kitti_camera_pixels(source["gps"], [frame["gps"] for frame in selected], size_wh, gsd)

    source_size = (source["width_px"], source["height_px"])
    source_gsd = float(source.get("meters_per_pixel", source["side_length_m"] / source_size[0]))
    if not source["north_aligned"] or source_size != size_wh or not np.isclose(source_gsd, gsd, rtol=1e-4):
        raise ValueError("Metropolis satellite orientation, dimensions, or GSD disagree with the fixed crop.")
    # XView3R maps the native world corners to the outermost pixel centres.
    corners = source["corner_world_xy"]
    top_left = np.asarray(corners["top_left"], dtype=np.float64)
    bottom_right = np.asarray(corners["bottom_right"], dtype=np.float64)
    extent = bottom_right - top_left
    if not (extent[0] > 0 and extent[1] < 0):
        raise ValueError("Metropolis satellite bounds must run east and south from the top-left corner.")
    centres = np.asarray([frame["camera_center_xyz"][:2] for frame in selected])
    return (centres - top_left) / extent * (size - 1)


@retry_dataset_read
def _read_episode_tile(path: Path, episode: Episode, source: dict, selected: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    crop = episode.crop
    x0, y0 = crop.origin_xy
    x1, y1 = x0 + crop.native_side_px, y0 + crop.native_side_px
    with Image.open(path) as image:
        width, height = image.size
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"Stored crop {(x0, y0, x1, y1)} exceeds tile {path} of size {image.size}.")
        pixels = _satellite_camera_pixels(episode, source, selected, image.size)
        if not np.isfinite(pixels).all() or (pixels < -1e-3).any() or (pixels > np.array(image.size) - 1 + 1e-3).any():
            raise ValueError(f"Annotated camera positions exceed the native satellite tile {path}.")
        tile = image.convert("RGB").crop((x0, y0, x1, y1))
        size = crop.output_side_px
        satellite = np.array(tile.resize((size, size), resample=Image.Resampling.BICUBIC))

    return satellite, pixels


def load_episode(root: Path, episode: Episode) -> EvaluationSample:
    """Load the stored tile, crop, and all views in exact manifest order."""
    if episode.dataset == "satmegadepth":
        return _load_megadepth_episode(root, episode)
    read_metadata = _kitti_metadata if episode.dataset == "satkitti" else _metropolis_metadata
    records, tile_path, source, selected = read_metadata(root, episode)
    satellite, pixels = _read_episode_tile(_asset(root, tile_path), episode, source, selected)
    crop = episode.crop
    views = [_ground_view(_asset(root, rgb), _asset(root, depth), frame, k, crop.output_side_px)
             for frame, k, rgb, depth in records]
    return _evaluation_sample(views, satellite, pixels, crop, tile_path)


def _load_megadepth_episode(root: Path, episode: Episode) -> EvaluationSample:
    selection = load_megadepth_selection(root, episode.scene_id, episode.view_ids)
    crop = episode.crop
    pixels = selection.camera_source_xy
    if not np.isclose(crop.native_gsd_m_per_px, selection.native_gsd, rtol=1e-4, atol=1e-6):
        raise ValueError("Stored MegaDepth crop GSD disagrees with the native map.")
    if (pixels < 0).any() or (pixels > np.asarray(selection.source_wh) - 1).any():
        raise ValueError("Annotated MegaDepth camera positions exceed the native satellite tile.")
    native_rgb = read_native_satellite_crop(selection.satellite_path, selection.source_wh, crop, stitched_jpeg=True)
    size = crop.output_side_px
    satellite = np.array(Image.fromarray(native_rgb).resize((size, size), Image.Resampling.BICUBIC))
    views = [load_ground_view(frame.rgb, frame.depth, frame.intrinsics, frame.camera_to_world[:, :3],
                              frame.camera_to_world[:, 3], (size, size)) for frame in selection.frames]
    return _evaluation_sample(views, satellite, pixels, crop, selection.satellite_path.relative_to(root).as_posix())


def _evaluation_sample(
    views: list[GroundView], satellite: np.ndarray, pixels: np.ndarray, crop: SquareSatelliteCrop, tile_path: str,
) -> EvaluationSample:
    rgb = torch.from_numpy(np.stack([view.rgb for view in views]))[None]
    return EvaluationSample(
        ground=rgb.permute(0, 1, 4, 2, 3).contiguous().float().div_(255.0),
        satellite=torch.from_numpy(satellite).permute(2, 0, 1)[None].contiguous().float().div_(255.0),
        world_to_camera_m=torch.from_numpy(np.stack([view.pose for view in views]))[None],
        world_points_m=torch.from_numpy(np.stack([view.world_points_m for view in views]))[None],
        depth_valid=torch.from_numpy(np.stack([view.depth_valid for view in views]))[None],
        annotated_camera_xy_m=crop.source_pixels_to_metric(torch.from_numpy(pixels)).float()[None],
        satellite_path=tile_path,
    )
