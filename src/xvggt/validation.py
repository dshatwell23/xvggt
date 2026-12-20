"""Checkpoint validation with the existing frozen XView3R episode list."""

import argparse
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from statistics import mean

import torch
from torch import distributed as dist

from .evaluate import _file_sha256, _summarize, _write_reports, evaluate_episodes
from .manifest import NUM_VIEWS, VALIDATION_MANIFEST_SHA256, VALIDATION_PER_DATASET, VALIDATION_SPLITS, load_validation_manifest
from .model.checkpoints import load_trained_weights
from .model.network import XVGGT


PROTOCOL = "xvggt-validation-v1"


def validate(
    model: XVGGT, roots: Mapping[str, Path], *, device: torch.device | str, limit_per_dataset: int | None = None,
    distributed: bool = False,
) -> tuple[list[dict], dict]:
    """Score the saved episodes with a loaded model and return rows and a checkpoint-selection summary."""
    if missing := VALIDATION_SPLITS.keys() - roots.keys():
        raise ValueError(f"Missing validation dataset roots: {sorted(missing)}.")
    if limit_per_dataset is not None and not 1 <= limit_per_dataset <= VALIDATION_PER_DATASET:
        raise ValueError(f"Validation limit must be in [1,{VALIDATION_PER_DATASET}].")

    episodes = load_validation_manifest(image_size=model.image_size)
    if limit_per_dataset is not None:
        counts: Counter[str] = Counter()
        selected = []
        for episode in episodes:
            if counts[episode.dataset] < limit_per_dataset:
                selected.append(episode)
                counts[episode.dataset] += 1
        episodes = tuple(selected)

    if distributed:
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rows = evaluate_episodes(model, episodes[rank::world], roots, device=device)
        shards = [None] * world
        dist.all_gather_object(shards, local_rows)
        rows = [shards[index % world][index // world] for index in range(len(episodes))]
    else:
        rows = evaluate_episodes(model, episodes, roots, device=device)
    return rows, _summarize_validation(rows)


def _summarize_validation(rows: list[dict]) -> dict:
    summaries = {}
    for dataset, split in VALIDATION_SPLITS.items():
        group = [row for row in rows if row["dataset"] == dataset]
        summaries[dataset] = {"split": split, "sequences_evaluated": len(group), **_summarize(group)}
    complete = all(dataset["sequences_evaluated"] == VALIDATION_PER_DATASET for dataset in summaries.values())
    comparable = complete and all(
        dataset["coverage"]["camera_count"] == VALIDATION_PER_DATASET * NUM_VIEWS
        and dataset["metrics"]["camera_localization_m_mean"] is not None
        for dataset in summaries.values()
    )
    selection_score = mean(dataset["metrics"]["camera_localization_m_mean"] for dataset in summaries.values()) if comparable else None
    return {
        "protocol": PROTOCOL,
        "manifest_sha256": VALIDATION_MANIFEST_SHA256,
        "sequences_evaluated": len(rows),
        "complete_validation": complete,
        "selection_score_m": selection_score,
        "datasets": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--megadepth-root", required=True, type=Path)
    parser.add_argument("--kitti-root", required=True, type=Path)
    parser.add_argument("--metropolis-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the validation reports")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--limit-per-dataset", type=int, help="Score the first N episodes per dataset for a smoke run")
    args = parser.parse_args()
    if args.limit_per_dataset is not None and not 1 <= args.limit_per_dataset <= VALIDATION_PER_DATASET:
        parser.error(f"--limit-per-dataset must be in [1,{VALIDATION_PER_DATASET}].")
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output_dir}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run in a GPU allocation or use --device cpu.")
    roots = {
        "satmegadepth": args.megadepth_root.resolve(strict=True),
        "satkitti": args.kitti_root.resolve(strict=True),
        "metropolis": args.metropolis_root.resolve(strict=True),
    }
    checkpoint = args.checkpoint.resolve(strict=True)
    print(f"Loading checkpoint {checkpoint}", flush=True)
    model = XVGGT()
    load_trained_weights(model, checkpoint)
    model.to(args.device)
    rows, summary = validate(model, roots, device=args.device, limit_per_dataset=args.limit_per_dataset)
    summary.update(
        dataset_roots={name: str(path) for name, path in roots.items()},
        checkpoint=str(checkpoint), checkpoint_sha256=_file_sha256(checkpoint),
        image_side_px=model.image_size, torch_version=str(torch.__version__),
        device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        inference_precision="fp16 autocast" if args.device == "cuda" else "fp32",
    )
    _write_reports(args.output_dir, rows, summary)
    print(f"Wrote evaluation to {args.output_dir}")
    for dataset, result in summary["datasets"].items():
        print(f"{dataset} camera_localization_m_mean = {result['metrics']['camera_localization_m_mean']}")
    if summary["selection_score_m"] is not None:
        print(f"selection_score_m = {summary['selection_score_m']}")


if __name__ == "__main__":
    main()
