"""One deterministic stream of balanced scene requests, sharded by update and rank."""

from collections.abc import Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from ..training_data import TrainingBatch, TrainingDataset, TrainingRequest, collate_training_batches


class TrainingBatches:
    def __init__(
        self, dataset: TrainingDataset, *, updates: int, world_size: int, ground_budget: int,
        max_scenes: int | None, fixed_views: int | None,
    ) -> None:
        if fixed_views is None:
            counts = dataset.default_counts
        else:
            if not 4 <= fixed_views <= 32 or any(
                not by_count[fixed_views] for by_count in dataset.eligible_scene_counts().values()
            ):
                raise ValueError(f"Both training sources need eligible scenes with {fixed_views} distinct views.")
            counts = (fixed_views,)
        if world_size < 1 or updates < 1 or ground_budget < max(counts) or (max_scenes is not None and max_scenes < 1):
            raise ValueError("The batch policy must fit at least one scene for every scheduled view count.")
        rng = np.random.default_rng(np.random.SeedSequence((dataset.seed, 0x42415443)))
        self.views = rng.choice(counts, size=updates)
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
