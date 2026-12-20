"""The two frozen X-VGGT public benchmark manifests."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
import math

import yaml

from .geometry import SquareSatelliteCrop


BENCHMARK_SIZE = 1024
NUM_VIEWS = 16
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
    satellite_source_index: int
    crop: SquareSatelliteCrop


def load_benchmark(dataset: str, *, image_size: int = 518) -> tuple[Episode, ...]:
    """Load the byte-verified manifest in its original sequence and view order."""
    path = files("xvggt").joinpath("benchmarks").joinpath(f"{dataset}.yaml")
    content = path.read_bytes()
    if sha256(content).hexdigest() != MANIFEST_HASHES[dataset]:
        raise ValueError(f"Frozen {dataset} manifest checksum mismatch.")
    manifest = yaml.safe_load(content)
    protocol = {"seed": 0, "target_num_sequences": BENCHMARK_SIZE, "num_ground_views": NUM_VIEWS}
    if manifest["version"] != 3 or manifest["protocol"] != protocol:
        raise ValueError(f"Unexpected {dataset} benchmark protocol.")

    episodes = []
    for row in manifest["episodes"]:
        key = row["sequence_id"]
        views = tuple(row["ground_view_ids"])
        if row["dataset_name"] != dataset or len(views) != NUM_VIEWS or len(set(views)) != NUM_VIEWS:
            raise ValueError(f"Invalid view selection for {dataset} {key}.")
        if row["reference_view_id"] not in (None, views[0]):
            raise ValueError(f"Reference camera must be the first view for {dataset} {key}.")
        native = row["satellite_crop"]
        crop = SquareSatelliteCrop(
            tuple(native["origin_xy"]), native["crop_side_px"], native["source_gsd_m_per_px"], image_size,
        )
        if not math.isclose(native["effective_side_m"], crop.native_side_px * crop.native_gsd_m_per_px):
            raise ValueError(f"Inconsistent satellite crop extent for {dataset} {key}.")
        episodes.append(Episode(dataset, row["split"], row["scene_id"], key, views, int(row["satellite_source_view_id"]), crop))

    if len(episodes) != BENCHMARK_SIZE or len({episode.sequence_id for episode in episodes}) != BENCHMARK_SIZE:
        raise ValueError(f"Expected {BENCHMARK_SIZE} distinct {dataset} episodes.")
    return tuple(episodes)
