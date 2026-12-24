"""Native training splits and view selection for Sat-MegaDepth and SatKITTI."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset_io import read_npz, retry_dataset_read
from .datasets import Frame, ViewSelection, _asset, _read_metadata, kitti_camera_pixels, load_megadepth_selection


MEGADEPTH_NEIGHBORHOOD_M = 80.0
KITTI_GSD_M_PER_PX = 0.2


@retry_dataset_read
def _read_tile_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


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
        size = _read_tile_size(tile)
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
        return load_megadepth_selection(self.root, self.scene_id, tuple(self.stems[index] for index in indices))


def _selected_scenes(native: tuple[str, ...], requested: tuple[str, ...] | None) -> tuple[str, ...]:
    if requested is None:
        return native
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= set(native):
        raise ValueError(f"Expected distinct scenes from the native training split, got {requested}.")
    return tuple(sorted(requested))


@retry_dataset_read
def _kitti_scene_ids(path: Path) -> tuple[str, ...]:
    # iterdir propagates directory read errors that glob can silently suppress.
    return tuple(sorted(file.stem for file in path.iterdir() if file.suffix == ".json"))


def load_kitti_scenes(root: Path, requested: tuple[str, ...] | None = None) -> tuple[KITTIScene, ...]:
    directory = root / "sequences/train"
    native = _kitti_scene_ids(directory)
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


@retry_dataset_read
def _read_split(path: Path) -> set[str]:
    return set(path.read_text().split())


@retry_dataset_read
def _read_stems(path: Path) -> tuple[str, ...]:
    with path.open(newline="") as stream:
        return tuple(row[0].strip() for row in csv.reader(stream) if row and row[0].strip())


def load_megadepth_scenes(root: Path, requested: tuple[str, ...] | None = None) -> tuple[MegaDepthScene, ...]:
    split_dir = root / "splits"
    blacklist = _read_split(split_dir / "blacklist.txt")
    native = tuple(sorted(_read_split(split_dir / "train.txt") - blacklist))
    scenes = []
    for scene in _selected_scenes(native, requested):
        directory = root / "pose_scores" / scene
        stems = _read_stems(directory / "stems_ground.csv")
        path = directory / "pose_scores.npz"
        ranked, distances = read_npz(path, "gg_ranking", "gg_dists")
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
