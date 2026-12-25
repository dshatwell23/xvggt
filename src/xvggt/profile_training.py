"""Measure one X-VGGT training batch configuration on a single device."""

import argparse
from collections import Counter
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import distributed as dist

from .model.checkpoints import initialize_from_vggt
from .model.network import XVGGT
from .train import _step_report, _training_step
from .training.batches import TrainingBatches, training_loader
from .training.schedule import REFERENCE, build_optimizer
from .training.state import write_json
from .training_data import TrainingDataset


WARMUP_UPDATES = 2
LR_STEP = REFERENCE.pretrained_start + REFERENCE.warmup
GIB = 1024 ** 3


def _measure(args, model, device, report):
    dataset = TrainingDataset(
        megadepth_root=Path(report["dataset_roots"]["satmegadepth"]), kitti_root=Path(report["dataset_roots"]["satkitti"]),
        version=args.version, samples=args.steps * args.scenes, seed=args.seed, image_size=model.image_size,
    )
    batches = TrainingBatches(dataset, updates=args.steps, world_size=1, ground_budget=args.views * args.scenes,
                              max_scenes=args.scenes, fixed_views=args.views)
    report["eligible_training_scenes"] = {name: counts[args.views] for name, counts in dataset.eligible_scene_counts().items()}
    iterator = iter(training_loader(dataset, batches.for_rank(0, 0, args.steps), workers=args.workers,
                                    pin_memory=device.type == "cuda"))
    initialize_from_vggt(model, Path(report["base_checkpoint"]))
    model.to(device).train()
    optimizer, clipping = build_optimizer(model)
    rates = REFERENCE.rates(LR_STEP)
    for update in range(1, args.steps + 1):
        report["attempted_update"] = update
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        batch = next(iterator)
        losses, norms = _training_step(model, optimizer, clipping, batch, device, bf16=device.type == "cuda", rates=rates)
        row = _step_report(batch, losses, norms, rates, device, started, update)
        report["steps"].append(row)
        rank = row["ranks"][0]
        memory = f", peak {rank['peak_allocated_bytes'] / GIB:.2f} GiB allocated" if device.type == "cuda" else ""
        print(f"Update {update}/{args.steps}, {rank['seconds']:.2f} s{memory}", flush=True)


def _summarize(report):
    ranks = [row["ranks"][0] for row in report["steps"]]
    datasets = Counter()
    for rank in ranks:
        datasets.update(rank["datasets"])
    timings = [rank["seconds"] for rank in ranks[WARMUP_UPDATES:]]
    summary = {"completed_updates": len(ranks), "measured_updates": len(timings), "scenes_by_dataset": dict(datasets)}
    if timings:
        seconds = median(timings)
        summary.update(median_update_seconds=seconds, scene_throughput_per_second=report["scenes_per_update"] / seconds)
        if report["status"] == "fit":
            summary["projected_fixed_batch_update_hours"] = seconds * REFERENCE.total_updates / 3600
    if ranks and "peak_allocated_bytes" in ranks[0]:
        for name in ("peak_allocated_bytes", "peak_reserved_bytes"):
            summary[name] = max(rank[name] for rank in ranks)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--megadepth-root", required=True, type=Path)
    parser.add_argument("--kitti-root", required=True, type=Path)
    parser.add_argument("--base-checkpoint", required=True, type=Path, help="Vanilla VGGT weights")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the small JSON report")
    parser.add_argument("--views", required=True, type=int, help="Distinct ground views per scene")
    parser.add_argument("--scenes", required=True, type=int, help="Scenes per update on this device")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if not 4 <= args.views <= 32 or args.scenes < 1 or args.steps <= WARMUP_UPDATES or min(args.seed, args.workers) < 0:
        parser.error("Expected 4–32 views, at least one scene and three updates, and a nonnegative seed and worker count.")
    if dist.is_initialized() or int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError("Run the capacity probe in a single process.")
    device = torch.device(args.device)
    if device.type == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("This probe requires a CUDA GPU with BF16 support.")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    roots = {name: str(path.resolve(strict=True)) for name, path in (
        ("satmegadepth", args.megadepth_root), ("satkitti", args.kitti_root),
    )}
    base = args.base_checkpoint.resolve(strict=True)
    if not base.is_file():
        raise ValueError(f"Expected a vanilla VGGT checkpoint file at {base}.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    model = XVGGT(version=args.version)
    report = {
        "model_version": model.version, "status": "fit", "device": args.device, "torch_version": str(torch.__version__), "seed": args.seed,
        "loader_workers": args.workers, "precision": "bf16" if args.device == "cuda" else "fp32",
        "image_side_px": model.image_size, "dataset_roots": roots, "base_checkpoint": str(base),
        "views_per_scene": args.views, "scenes_per_update": args.scenes,
        "ground_images_per_update": args.views * args.scenes, "joint_images_per_update": (args.views + 1) * args.scenes,
        "requested_updates": args.steps, "timing_warmup_updates": WARMUP_UPDATES,
        "reference_completed_updates_for_lr": LR_STEP, "steps": [],
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        report.update(gpu_name=properties.name, gpu_total_bytes=properties.total_memory,
                      gpu_free_at_start_bytes=torch.cuda.mem_get_info(device)[0])
    try:
        _measure(args, model, device, report)
    except torch.cuda.OutOfMemoryError as exc:
        if device.type != "cuda":
            raise
        report.update(status="oom", error=str(exc), oom_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      oom_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    report["summary"] = _summarize(report)
    path = args.output_dir / "profile.json"
    write_json(path, report)
    print(f"{report['status'].upper()} for {args.scenes} scene(s) × {args.views} ground views. Report in {path}", flush=True)


if __name__ == "__main__":
    main()
