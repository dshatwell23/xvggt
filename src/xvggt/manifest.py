"""Frozen public benchmark and checkpoint-validation manifests."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
import math

import yaml

from .geometry import SquareSatelliteCrop


BENCHMARK_SIZE = 1024
NUM_VIEWS = 16
VALIDATION_PER_DATASET = 256
VALIDATION_SPLITS = {"satmegadepth": "test", "satkitti": "test", "metropolis": "val"}
VALIDATION_MANIFEST_SHA256 = "54069da2935011e4b1afd4fa4015b09402b36e22f0567a1aff528d1774a768fb"
MANIFEST_HASHES = {
    "satkitti": "ae619ffd08bfdc3eba468d5db44d9a7c94921e2fe846c84f4606ff7cb81c5f95",
    "metropolis": "7752a355a67b27299ed17a021113468a8f44c005bd88e6312747a97458533948",
}


@dataclass(frozen=True)
class Episode:
    dataset: str
    split: str
    scene_id: str
    sequence_id: str
    view_ids: tuple[str, ...]
    satellite_source_index: int | None  # MegaDepth uses the scene's single stitched tile.
    crop: SquareSatelliteCrop


def _read_frozen_manifest(filename: str, expected_hash: str, protocol: dict) -> list[dict]:
    content = files("xvggt").joinpath("benchmarks").joinpath(filename).read_bytes()
    if sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"Frozen {filename} manifest checksum mismatch.")
    manifest = yaml.safe_load(content)
    if manifest["version"] != 3 or manifest["protocol"] != protocol:
        raise ValueError(f"Unexpected frozen protocol in {filename}.")
    return manifest["episodes"]


def _episode(row: dict, image_size: int) -> Episode:
    dataset, key = row["dataset_name"], row["sequence_id"]
    views = tuple(row["ground_view_ids"])
    if len(views) != NUM_VIEWS or len(set(views)) != NUM_VIEWS:
        raise ValueError(f"Invalid view selection for {dataset} {key}.")
    if row["reference_view_id"] not in (None, views[0]):
        raise ValueError(f"Reference camera must be the first view for {dataset} {key}.")
    native = row["satellite_crop"]
    crop = SquareSatelliteCrop(
        tuple(native["origin_xy"]), native["crop_side_px"], native["source_gsd_m_per_px"], image_size,
    )
    if not math.isclose(native["effective_side_m"], crop.native_side_px * crop.native_gsd_m_per_px):
        raise ValueError(f"Inconsistent satellite crop extent for {dataset} {key}.")
    source = row["satellite_source_view_id"]
    if (source is None) != (dataset == "satmegadepth"):
        raise ValueError(f"Misconfigured satellite source for {dataset} {key}.")
    return Episode(dataset, row["split"], row["scene_id"], key, views, None if source is None else int(source), crop)


def load_benchmark(dataset: str, *, image_size: int = 518) -> tuple[Episode, ...]:
    """Load the byte-verified public manifest in its original sequence and view order."""
    protocol = {"seed": 0, "target_num_sequences": BENCHMARK_SIZE, "num_ground_views": NUM_VIEWS}
    rows = _read_frozen_manifest(f"{dataset}.yaml", MANIFEST_HASHES[dataset], protocol)
    episodes = tuple(_episode(row, image_size) for row in rows)
    if any(episode.dataset != dataset for episode in episodes):
        raise ValueError(f"Unexpected dataset in the {dataset} benchmark.")
    if len(episodes) != BENCHMARK_SIZE or len({episode.sequence_id for episode in episodes}) != BENCHMARK_SIZE:
        raise ValueError(f"Expected {BENCHMARK_SIZE} distinct {dataset} episodes.")
    return episodes


def load_validation_manifest(*, image_size: int = 518) -> tuple[Episode, ...]:
    """Replay the existing XView3R validation rows, including their stored crop windows."""
    expected = Counter({(name, split): VALIDATION_PER_DATASET for name, split in VALIDATION_SPLITS.items()})
    protocol = {
        "name": "xvggt_centroid_crop_v2", "seed": 20260912,
        "target_num_sequences": sum(expected.values()), "num_ground_views": NUM_VIEWS,
    }
    rows = _read_frozen_manifest("validation.yaml", VALIDATION_MANIFEST_SHA256, protocol)
    episodes = tuple(_episode(row, image_size) for row in rows)
    if Counter((ep.dataset, ep.split) for ep in episodes) != expected:
        raise ValueError("Expected 256 validation episodes from each agreed native split.")
    if len({(ep.dataset, ep.sequence_id) for ep in episodes}) != len(episodes):
        raise ValueError("The frozen validation manifest repeats a sequence identity.")
    for episode in episodes:
        crop = episode.crop
        if episode.dataset != "satmegadepth" and not math.isclose(crop.native_side_px * crop.native_gsd_m_per_px, 150.0):
            raise ValueError(f"Expected a fixed 150 m validation crop for {episode.sequence_id}.")
    return episodes
