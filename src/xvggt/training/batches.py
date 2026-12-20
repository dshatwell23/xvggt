"""One deterministic stream of balanced scene requests, sharded by update and rank."""

from collections.abc import Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from ..training_data import TrainingBatch, TrainingDataset, TrainingRequest, collate_training_batches


LONG_VIEW_RANGE = (24, 32)
LONG_VIEW_INTERVAL = 10


class TrainingBatches:
    def __init__(
        self, dataset: TrainingDataset, *, updates: int, world_size: int, ground_budget: int,
        max_scenes: int | None, fixed_views: int | None, mix_long_views: bool = False,
    ) -> None:
        if fixed_views is None:
            counts = dataset.default_counts
        else:
            if not 4 <= fixed_views <= 32 or any(
                not by_count[fixed_views] for by_count in dataset.eligible_scene_counts().values()
            ):
                raise ValueError(f"Both training sources need eligible scenes with {fixed_views} distinct views.")
            counts = (fixed_views,)
        upper = max(counts)
        if mix_long_views:
            lower, upper = LONG_VIEW_RANGE
            if fixed_views is not None or updates % LONG_VIEW_INTERVAL:
                raise ValueError("The long-view mix requires variable view counts and a whole number of ten-update blocks.")
            eligible = dataset.eligible_scene_counts()
            if any(not by_count[views] for by_count in eligible.values() for views in range(lower, upper + 1)):
                raise ValueError(f"Both training sources need eligible scenes across the {lower}–{upper} view range.")
        if world_size < 1 or updates < 1 or ground_budget < upper or (max_scenes is not None and max_scenes < 1):
            raise ValueError("The batch policy must fit at least one scene for every scheduled view count.")
        rng = np.random.default_rng(np.random.SeedSequence((dataset.seed, 0x42415443)))
        self.views = rng.choice(counts, size=updates)
        if mix_long_views:
            # Give every ten-update block one long batch without changing its other draws.
            long_rng = np.random.default_rng(np.random.SeedSequence((dataset.seed, 0x4C4F4E47)))
            blocks = np.arange(0, updates, LONG_VIEW_INTERVAL)
            indices = blocks + long_rng.integers(LONG_VIEW_INTERVAL, size=len(blocks))
            self.views[indices] = long_rng.integers(lower, upper + 1, size=len(blocks))
        self.scenes_per_rank = ground_budget // self.views
        if max_scenes is not None:
            self.scenes_per_rank = np.minimum(self.scenes_per_rank, max_scenes)
        self.offsets = np.concatenate(([0], np.cumsum(self.scenes_per_rank * world_size, dtype=np.int64)))
        self.world_size = world_size
        if self.offsets[-1] > len(dataset):
            raise ValueError("The training dataset must cover the complete global request stream.")

    def for_rank(self, rank: int, start: int, stop: int) -> Sampler[list[TrainingRequest]]:
        if not 0 <= rank < self.world_size or not 0 <= start <= stop <= len(self.views):
            raise ValueError("Invalid rank or update range for the training stream.")
        return _RankBatches(self, rank, start, stop)


class _RankBatches(Sampler[list[TrainingRequest]]):
    def __init__(self, plan: TrainingBatches, rank: int, start: int, stop: int) -> None:
        self.plan, self.rank, self.start, self.stop = plan, rank, start, stop

    def __iter__(self) -> Iterator[list[TrainingRequest]]:
        for step in range(self.start, self.stop):
            views = int(self.plan.views[step])
            count = int(self.plan.scenes_per_rank[step])
            start = int(self.plan.offsets[step]) + self.rank * count
            yield [TrainingRequest(index, num_views=views) for index in range(start, start + count)]

    def __len__(self) -> int:
        return self.stop - self.start


def training_loader(
    dataset: TrainingDataset, batches: Sampler[list[TrainingRequest]], *, workers: int, pin_memory: bool,
) -> DataLoader[TrainingBatch]:
    # DataLoader iterator construction must not advance the model's RNG on resume.
    return DataLoader(
        dataset, batch_sampler=batches, collate_fn=collate_training_batches, num_workers=workers,
        pin_memory=pin_memory, generator=torch.Generator().manual_seed(dataset.seed),
        multiprocessing_context="spawn" if workers else None,
    )
