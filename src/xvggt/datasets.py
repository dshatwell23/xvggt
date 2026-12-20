"""Replay fixed KITTI and Metropolis examples from native dataset assets."""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import Tensor

from .manifest import Episode
from .preprocessing import preprocess_ground_view


@dataclass(frozen=True)
class EvaluationSample:
    ground: Tensor  # [1,V,3,H,W] RGB in [0,1]
    satellite: Tensor  # [1,3,H,W] RGB in [0,1]
    world_to_camera_m: Tensor  # [1,V,3,4] ENU metres to camera metres
    world_points_m: Tensor  # [1,V,H,W,3] ENU metres
    depth_valid: Tensor  # [1,V,H,W], including valid resized image content
    annotated_camera_xy_m: Tensor  # [1,V,2] crop-centred east/north metres
    satellite_path: str  # Relative to the dataset root.


@lru_cache(maxsize=8)
def _read_metadata(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _asset(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a dataset-relative asset path, got {relative!r}.")
    return root / path


def _read_depth(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Could not decode depth {path}.")
    depth = raw[..., 0] if raw.ndim == 3 else raw
    depth = depth.astype(np.float32)
    if raw.dtype == np.uint16:
        depth /= 256.0
    depth[~np.isfinite(depth) | (depth <= 0)] = 0.0
    return depth


def _ground_view(rgb_path: Path, depth_path: Path, frame: dict, intrinsics, size: int):
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    k = np.asarray(intrinsics, dtype=np.float32).reshape(3, 3)
    rgb, depth, k = preprocess_ground_view(rgb, _read_depth(depth_path), k, (size, size))
    rotation = np.asarray(frame["R_c2w"], dtype=np.float32).reshape(3, 3)
    centre = np.asarray(frame["t_c2w"], dtype=np.float32).reshape(3)
    if not np.isfinite(rotation).all() or not np.isfinite(centre).all():
        raise ValueError(f"Non-finite camera pose for {rgb_path}.")
    pose = np.concatenate((rotation.T, -(rotation.T @ centre[:, None])), axis=1)

    # Camera-Z depth back-projects to [H,W,3] points using the resized intrinsics.
    rows, cols = np.indices(depth.shape, dtype=np.float32)
    x = (cols - k[0, 2]) * depth / k[0, 0]
    y = (rows - k[1, 2]) * depth / k[1, 1]
    world_points = np.stack((x, y, depth), axis=-1) @ rotation.T + centre
    valid = depth > 0
    world_points[~valid] = 0.0
    return rgb, pose, world_points, valid


def _kitti_metadata(root: Path, episode: Episode):
    frames = _read_metadata(root / "sequences" / episode.split / f"{episode.scene_id}.json")["frame_data"]
    selected = [frames[int(index)] for index in episode.view_ids]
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
    source = samples[episode.satellite_source_index]["sat"]
    return records, source["path"], source, selected


def _satellite_camera_pixels(episode: Episode, source: dict, selected: list[dict], size_wh: tuple[int, int]):
    """Return annotated native tile pixel centres in [column,row] order."""
    size = np.asarray(size_wh, dtype=np.float64)
    gsd = episode.crop.native_gsd_m_per_px
    if episode.dataset == "satkitti":
        source_gps = np.asarray(source["gps"][:2])
        delta = np.asarray([frame["gps"][:2] for frame in selected]) - source_gps
        east = delta[:, 1] * np.cos(np.deg2rad(source_gps[0])) * 111_320.0
        south = -delta[:, 0] * 111_320.0
        return (size - 1) / 2 + np.stack((east, south), axis=-1) / gsd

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


def load_episode(root: Path, episode: Episode) -> EvaluationSample:
    """Load the stored tile, crop, and all views in exact manifest order."""
    read_metadata = _kitti_metadata if episode.dataset == "satkitti" else _metropolis_metadata
    records, tile_path, source, selected = read_metadata(root, episode)
    crop = episode.crop
    x0, y0 = crop.origin_xy
    x1, y1 = x0 + crop.native_side_px, y0 + crop.native_side_px
    with Image.open(_asset(root, tile_path)) as image:
        width, height = image.size
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"Stored crop {(x0, y0, x1, y1)} exceeds tile {tile_path} of size {image.size}.")
        pixels = _satellite_camera_pixels(episode, source, selected, image.size)
        if not np.isfinite(pixels).all() or (pixels < -1e-3).any() or (pixels > np.array(image.size) - 1 + 1e-3).any():
            raise ValueError(f"Annotated camera positions exceed the native satellite tile {tile_path}.")
        tile = image.convert("RGB").crop((x0, y0, x1, y1))
        size = crop.output_side_px
        satellite = np.array(tile.resize((size, size), resample=Image.Resampling.BICUBIC))

    views = [_ground_view(_asset(root, rgb), _asset(root, depth), frame, k, size)
             for frame, k, rgb, depth in records]
    rgb, poses, points, masks = (torch.from_numpy(np.stack(items))[None] for items in zip(*views, strict=True))
    return EvaluationSample(
        ground=rgb.permute(0, 1, 4, 2, 3).contiguous().float().div_(255.0),
        satellite=torch.from_numpy(satellite).permute(2, 0, 1)[None].contiguous().float().div_(255.0),
        world_to_camera_m=poses,
        world_points_m=points,
        depth_valid=masks,
        annotated_camera_xy_m=crop.source_pixels_to_metric(torch.from_numpy(pixels)).float()[None],
        satellite_path=tile_path,
    )
