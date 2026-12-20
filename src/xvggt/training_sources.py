"""Native training splits and view selection for Sat-MegaDepth and SatKITTI."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .datasets import _asset, _read_metadata, kitti_camera_pixels


MEGADEPTH_NEIGHBORHOOD_M = 80.0
KITTI_GSD_M_PER_PX = 0.2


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
class KITTIScene:
    root: Path
    scene_id: str
    frames: tuple[dict, ...]
    intervals: tuple[tuple[int, int], ...]

    @property
    def view_capacity(self) -> int:
        return max(end - start for start, end in self.intervals)

    def select(self, views: int, seed: int) -> ViewSelection:
        rng = np.random.default_rng(np.random.SeedSequence((seed, 0x4B495454)))
        eligible = [(start, end) for start, end in self.intervals if end - start >= views]
        start, end = eligible[int(rng.integers(len(eligible)))]
        indices = np.sort(rng.choice(np.arange(start, end), size=views, replace=False))
        selected = [self.frames[index] for index in indices]
        frames = tuple(Frame(
            str(index), _asset(self.root / "raw/data", frame["rgb"]),
            _asset(self.root / "depth/data_depth_annotated", frame["depth"]),
            np.asarray(frame["K"], dtype=np.float32).reshape(3, 3),
            np.column_stack((np.asarray(frame["R_c2w"], dtype=np.float32).reshape(3, 3),
                             np.asarray(frame["t_c2w"], dtype=np.float32).reshape(3))),
            np.asarray(frame["gps"][:2], dtype=np.float64),
        ) for index, frame in zip(indices, selected, strict=True))
        source = selected[views // 2]
        tile = _asset(self.root / "sat/data", source["sat"])
        with Image.open(tile) as image:
            size = image.size
        pixels = kitti_camera_pixels(source["gps"], [frame.gps for frame in frames], size)
        return ViewSelection(frames, tile, size, pixels, KITTI_GSD_M_PER_PX)


@dataclass(frozen=True)
class MegaDepthScene:
    root: Path
    scene_id: str
    stems: tuple[str, ...]
    neighbors: tuple[np.ndarray, ...]

    @property
    def view_capacity(self) -> int:
        return 1 + max(len(row) for row in self.neighbors)

    def select(self, views: int, seed: int) -> ViewSelection:
        rng = np.random.default_rng(np.random.SeedSequence((seed, 0x56494557)))
        eligible = [index for index, row in enumerate(self.neighbors) if len(row) >= views - 1]
        reference = int(rng.choice(eligible))
        indices = [reference, *rng.choice(self.neighbors[reference], size=views - 1, replace=False)]
        frames = tuple(self._frame(self.stems[index]) for index in indices)
        directory = self.root / "sat" / self.scene_id
        with_map = np.load(directory / "stitched_z20_latlon.npy", mmap_mode="r", allow_pickle=False)
        pixels, gsd = _megadepth_satellite_geometry(np.stack([frame.gps for frame in frames]), with_map)
        height, width = with_map.shape[:2]
        return ViewSelection(frames, directory / "stitched_z20.jpg", (width, height), pixels, gsd)

    def _frame(self, stem: str) -> Frame:
        base = self.root / "processed" / self.scene_id
        with np.load(_asset(base, f"{stem}.npz"), allow_pickle=False) as camera:
            matrix = np.asarray(camera["cam2world"], dtype=np.float32)
            intrinsics = np.asarray(camera["intrinsics"], dtype=np.float32)
            gps = np.asarray(camera["gps"], dtype=np.float64)
        if matrix.shape != (4, 4) or intrinsics.shape != (3, 3) or gps.shape != (2,):
            raise ValueError(f"Malformed camera metadata in {base / (stem + '.npz')}.")
        return Frame(stem, _asset(base, f"{stem}.jpg"), _asset(base, f"{stem}.exr"), intrinsics, matrix[:3], gps)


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


def _selected_scenes(native: tuple[str, ...], requested: tuple[str, ...] | None) -> tuple[str, ...]:
    if requested is None:
        return native
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= set(native):
        raise ValueError(f"Expected distinct scenes from the native training split, got {requested}.")
    return tuple(sorted(requested))


def load_kitti_scenes(root: Path, requested: tuple[str, ...] | None = None) -> tuple[KITTIScene, ...]:
    directory = root / "sequences/train"
    native = tuple(sorted(file.stem for file in directory.glob("*.json")))
    if not native:
        raise FileNotFoundError(f"No native KITTI training scene metadata in {directory}.")
    scenes = []
    for scene in _selected_scenes(native, requested):
        path = directory / f"{scene}.json"
        data = _read_metadata(path)
        frames = tuple(data["frame_data"])
        intervals = tuple(tuple(interval) for interval in data["intervals"])
        if not intervals or any(not 0 <= start < end <= len(frames) for start, end in intervals):
            raise ValueError(f"Invalid or empty training intervals in {path}.")
        scenes.append(KITTIScene(root, scene, frames, intervals))
    return tuple(scenes)


def load_megadepth_scenes(root: Path, requested: tuple[str, ...] | None = None) -> tuple[MegaDepthScene, ...]:
    split_dir = root / "splits"
    blacklist = set((split_dir / "blacklist.txt").read_text().split())
    native = tuple(sorted(set((split_dir / "train.txt").read_text().split()) - blacklist))
    scenes = []
    for scene in _selected_scenes(native, requested):
        directory = root / "pose_scores" / scene
        with (directory / "stems_ground.csv").open(newline="") as stream:
            stems = tuple(row[0].strip() for row in csv.reader(stream) if row and row[0].strip())
        path = directory / "pose_scores.npz"
        with np.load(path, allow_pickle=False) as scores:
            ranked, distances = scores["gg_ranking"], scores["gg_dists"]
        if not stems or len(stems) != len(set(stems)) or ranked.shape != distances.shape or ranked.ndim != 2 or ranked.shape[0] != len(stems):
            raise ValueError(f"Inconsistent ground stems and pose score arrays in {directory}.")
        if not np.issubdtype(ranked.dtype, np.integer) or ((ranked < -1) | (ranked >= len(stems))).any():
            raise ValueError(f"Invalid ranked frame indices in {path}.")
        neighbors = []
        for reference, (indices, distance) in enumerate(zip(ranked, distances, strict=True)):
            valid = (indices >= 0) & (indices != reference) & (distance >= 0) & (distance <= MEGADEPTH_NEIGHBORHOOD_M)
            nearby = indices[valid]
            _, first = np.unique(nearby, return_index=True)
            neighbors.append(nearby[np.sort(first)].astype(np.int32))
        scenes.append(MegaDepthScene(root, scene, stems, tuple(neighbors)))
    if not scenes:
        raise ValueError(f"No native MegaDepth training scenes in {split_dir / 'train.txt'}.")
    return tuple(scenes)
