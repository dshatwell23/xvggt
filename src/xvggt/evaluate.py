"""Evaluate X-VGGT on one frozen 1,024-sequence public benchmark."""

import argparse
from collections.abc import Callable, Mapping, Sequence
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import torch

from .datasets import EvaluationSample, load_episode
from .manifest import BENCHMARK_SIZE, MANIFEST_HASHES, Episode, load_benchmark
from .metrics import MIN_TRANSLATION_BASELINE_M, POSE_THRESHOLDS_DEG, score_episode
from .model.checkpoints import load_model
from .model.network import XVGGT, XVGGTOutput


PROTOCOL = "xvggt-public-v1"
HEADLINE_METRICS = ("camera_localization_m_mean", "camera_heading_deg_mean", "dense_georegistration_m_mean", "joint_auc@30")
COUNT_FIELDS = (
    "camera_count", "camera_heading_count", "camera_heading_undefined_count", "dense_valid_depth_count",
    "dense_eligible_pixel_count", "dense_prediction_outside_count", "relative_rotation_pair_count",
    "relative_translation_pair_count", "relative_translation_excluded_pair_count", "reconstruction_rotation_only_count",
)
EpisodeObserver = Callable[[Episode, EvaluationSample, XVGGTOutput, dict], None]


def _summarize(rows: list[dict]) -> dict:
    coverage = {key: sum(row[key] for row in rows) for key in COUNT_FIELDS}
    coverage.update(
        dense_sequences=sum(row["dense_eligible_pixel_count"] > 0 for row in rows),
        heading_sequences=sum(row["camera_heading_count"] > 0 for row in rows),
        translation_sequences=sum(row["relative_translation_pair_count"] > 0 for row in rows),
    )
    metrics = {}
    for key in rows[0]:
        if key in COUNT_FIELDS or key in {"dataset", "sequence_id", "scene_id", "satellite_path"}:
            continue
        values = [row[key] for row in rows if row[key] is not None]
        metrics[key] = mean(values) if values else None
    return {"metrics": metrics, "coverage": coverage}


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def evaluate_episodes(
    model: XVGGT, episodes: Sequence[Episode], roots: Mapping[str, Path], *, device: torch.device | str,
    on_episode: EpisodeObserver | None = None,
) -> list[dict]:
    """Score fixed episodes and optionally consume each prediction before releasing it."""
    device_type = torch.device(device).type
    modes = [(module, module.training) for module in model.modules()]
    rows = []
    try:
        model.eval()
        for index, episode in enumerate(episodes, start=1):
            dataset = episode.dataset
            try:
                sample = load_episode(roots[dataset], episode)
                with torch.autocast(device_type, dtype=torch.float16, enabled=device_type == "cuda"):
                    gsd = torch.tensor([episode.crop.output_gsd_m_per_px], device=device)
                    output = model(sample.ground.to(device), sample.satellite.to(device), satellite_gsd=gsd)
                with torch.autocast(device_type, enabled=False):
                    metrics = score_episode(output, sample, episode.crop)
                if on_episode is not None:
                    on_episode(episode, sample, output, metrics)
            except Exception as exc:
                raise RuntimeError(f"{dataset} {episode.sequence_id} ({episode.scene_id}): {exc}") from exc
            rows.append({
                "dataset": dataset, "sequence_id": episode.sequence_id, "scene_id": episode.scene_id,
                "satellite_path": sample.satellite_path, **metrics,
            })
            del sample, output
            if index == 1 or index % 16 == 0 or index == len(episodes):
                print(f"Scored {index}/{len(episodes)} sequences ({dataset} {episode.sequence_id})", flush=True)
    finally:
        for module, was_training in modes:
            module.training = was_training
    return rows


def evaluate(model: XVGGT, dataset: str, root: Path, *, device: str, limit: int | None = None) -> list[dict]:
    """Stream the public benchmark, with an optional prefix for smoke tests."""
    if limit is not None and not 1 <= limit <= BENCHMARK_SIZE:
        raise ValueError(f"Sequence limit must be between 1 and {BENCHMARK_SIZE}.")
    episodes = load_benchmark(dataset, image_size=model.image_size)[:limit]
    model.to(device).eval()
    return evaluate_episodes(model, episodes, {dataset: root}, device=device)


def _write_reports(output_dir: Path, rows: list[dict], summary: dict) -> None:
    output_dir.mkdir(parents=True)
    with (output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(MANIFEST_HASHES))
    parser.add_argument("--dataset-root", required=True, type=Path, help="Native dataset root")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the metrics and summary")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--limit", type=int, help="Score only the first N frozen sequences for a smoke run")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= BENCHMARK_SIZE:
        parser.error(f"--limit must be between 1 and {BENCHMARK_SIZE}.")
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output_dir}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run in a GPU allocation or use --device cpu.")
    root = args.dataset_root.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    print(f"Loading checkpoint {checkpoint}", flush=True)
    model = load_model(checkpoint)
    rows = evaluate(model, args.dataset, root, device=args.device, limit=args.limit)
    summary = {
        "protocol": PROTOCOL,
        "dataset": args.dataset, "model_version": model.version,
        "dataset_root": str(root),
        "benchmark_size": BENCHMARK_SIZE,
        "sequences_evaluated": len(rows),
        "complete_benchmark": len(rows) == BENCHMARK_SIZE,
        "manifest_sha256": MANIFEST_HASHES[args.dataset],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _file_sha256(checkpoint),
        "torch_version": str(torch.__version__),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "inference_precision": "fp16 autocast" if args.device == "cuda" else "fp32",
        "image_side_px": model.image_size,
        "relative_pose_thresholds_deg": POSE_THRESHOLDS_DEG,
        "min_translation_baseline_m": MIN_TRANSLATION_BASELINE_M,
        **_summarize(rows),
    }

    _write_reports(args.output_dir, rows, summary)
    print(f"Wrote evaluation to {args.output_dir}")
    for name in HEADLINE_METRICS:
        print(f"{name} = {summary['metrics'][name]}")


if __name__ == "__main__":
    main()
