"""Train direct-regression X-VGGT on MegaDepth and KITTI with fixed validation."""

import argparse
from collections import Counter
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from datetime import timedelta
from functools import partial
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback
from uuid import uuid4

import torch
from torch import distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record
from torch.nn.parallel import DistributedDataParallel

from .evaluate import _file_sha256
from .figures import check_validation_figures, write_validation_figures
from .manifest import VALIDATION_MANIFEST_SHA256
from .model.checkpoints import initialize_from_vggt
from .model.network import XVGGT
from .training.batches import LONG_VIEW_INTERVAL, LONG_VIEW_RANGE, TrainingBatches, training_loader
from .training.losses import compute_training_losses
from .training.schedule import REFERENCE, SMOKE, build_optimizer
from .training.state import (
    capture_rng, epoch_directory, load_resume, lock_run, open_step_log, publish_epoch,
    refresh_checkpoint_pointers, restore_rng, save_resume, write_json,
)
from .training.telemetry import log_training, log_validation, open_tensorboard, restore_training_event, training_log_step
from .training_data import TrainingDataset
from .validation import PROTOCOL as VALIDATION_PROTOCOL, select_figure_sequences, validate


def _gather(value):
    if not dist.is_initialized():
        return [value]
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, value)
    return gathered


def _training_step(model, optimizer, clipping, batch, device, *, bf16: bool, rates: dict):
    for group in optimizer.param_groups:
        group["lr"] = rates[group["name"]]
    batch = batch.to(device, non_blocking=device.type == "cuda")
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        output = model(batch.ground, batch.satellite, satellite_gsd=batch.satellite_gsd)
    losses = compute_training_losses(output, batch)
    losses["objective"].backward()
    norms = {
        family: torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        for family, parameters in clipping.items()
    }
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {name: value.detach() for name, value in losses.items()}, norms


def _step_report(batch, losses, norms, rates, device, started, completed, *, data_wait_seconds=None):
    memory = {}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        memory = {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    timing = {"data_wait_seconds": data_wait_seconds} if data_wait_seconds is not None else {}
    scenes, views = batch.ground.shape[:2]
    ranks = _gather({
        "example_ids": [plan.request.index for plan in batch.plans],
        "datasets": dict(Counter(plan.dataset for plan in batch.plans)),
        "scenes": scenes, "ground_images": scenes * views, "joint_images": scenes * (views + 1),
        "seconds": perf_counter() - started, **timing, **memory,
    })
    averaged = torch.stack(tuple(losses.values()))
    if dist.is_initialized():
        dist.all_reduce(averaged)
        averaged /= len(ranks)
    seconds = max(rank["seconds"] for rank in ranks)
    return {
        "completed_updates": completed, "views_per_scene": views, "learning_rates": rates,
        "losses": dict(zip(losses, averaged.tolist(), strict=True)),
        "gradient_norms_before_clipping": {name: norm.item() for name, norm in norms.items()},
        "global_scenes_per_second": sum(rank["scenes"] for rank in ranks) / seconds,
        "ranks": ranks,
    }


def _validate_epoch(model, directory, roots, device, recipe, completed, limit, figure_sequences, writer):
    epoch = completed // recipe.steps_per_epoch
    distributed = dist.is_initialized()
    primary = not distributed or dist.get_rank() == 0
    published = epoch_directory(directory, epoch)
    figure_dir = directory / "figures" / published.name
    staging = figure_dir.with_name(f".{figure_dir.name}.pending")
    pending = [primary and not published.exists(), None]
    if pending[0] and not figure_dir.exists():
        staging.mkdir(parents=True, exist_ok=True)
        pending[1] = str(staging)
    if distributed:
        dist.broadcast_object_list(pending, src=0, device=device)
    should_validate, staging_path = pending
    summary = None
    if should_validate:
        render = None
        if staging_path is not None:
            render = partial(write_validation_figures, directory=Path(staging_path), selection=figure_sequences)
        cuda_devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            rows, summary = validate(model, roots, device=device, limit_per_dataset=limit,
                                     distributed=distributed, on_episode=render)
        if primary:
            check_validation_figures(staging if render is not None else figure_dir, figure_sequences)
            if render is not None:
                staging.rename(figure_dir)
            summary["image_side_px"] = model.image_size
            summary["inference_precision"] = "fp16 autocast" if device.type == "cuda" else "fp32"
            publish_epoch(directory, model, epoch, completed, rows, summary)
            errors = ", ".join(f"{name}={result['metrics']['camera_localization_m_mean']:.4f}"
                               for name, result in summary["datasets"].items())
            print(f"Epoch {epoch} camera localization (m) {errors}", flush=True)
            if summary["selection_score_m"] is not None:
                print(f"Selection score (m) {summary['selection_score_m']:.4f}", flush=True)
    if primary:
        # On resume the boundary event is purged along with the last training event.
        if summary is None:
            summary = json.loads((published / "summary.json").read_text(encoding="utf-8"))
        log_validation(writer, summary, completed)
        refresh_checkpoint_pointers(directory, through_epoch=epoch, final_epoch=recipe.epochs)
    if distributed:
        dist.barrier()


def _run(args, device: torch.device, rank: int, world: int) -> None:
    recipe = SMOKE if args.smoke else REFERENCE
    stop = recipe.total_updates if args.stop_after is None else args.stop_after
    if not 1 <= stop <= recipe.total_updates:
        raise ValueError(f"--stop-after must be in [1,{recipe.total_updates}].")
    max_scenes = 1 if args.smoke and args.max_scenes_per_rank is None else args.max_scenes_per_rank
    views = 4 if args.smoke and args.views is None else args.views
    bf16 = args.precision == "bf16" or (args.precision is None and device.type == "cuda")
    if bf16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 training requires CUDA BF16 support.")
    root = args.output_dir.resolve()
    if not args.resume:
        base = args.base_checkpoint.resolve(strict=True)
        if not base.is_file():
            raise ValueError(f"Expected a vanilla VGGT checkpoint file at {base}.")
    roots = {name: path.resolve(strict=True) for name, path in (
        ("satmegadepth", args.megadepth_root), ("satkitti", args.kitti_root), ("metropolis", args.metropolis_root),
    )}
    # Each rank keeps the whole request catalog and decodes only its assigned requests.
    train_scenes = (tuple(args.megadepth_scene or ()), tuple(args.kitti_scene or ()))
    torch.manual_seed(args.seed)
    model = XVGGT(version=args.version)
    dataset = TrainingDataset(
        megadepth_root=roots["satmegadepth"], kitti_root=roots["satkitti"], seed=args.seed, image_size=model.image_size,
        version=args.version, samples=recipe.total_updates * world * (args.ground_image_budget // 4),
        megadepth_scenes=train_scenes[0] or None, kitti_scenes=train_scenes[1] or None,
    )
    batches = TrainingBatches(dataset, updates=recipe.total_updates, world_size=world, ground_budget=args.ground_image_budget,
                              max_scenes=max_scenes, fixed_views=views, mix_long_views=args.mix_long_views)
    settings = {
        "model_version": args.version, "schedule": asdict(recipe), "seed": args.seed, "world_size": world, "device_type": device.type,
        "precision": "bf16" if bf16 else "fp32", "torch_version": str(torch.__version__), "image_size": model.image_size,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "dataset_roots": {name: str(path) for name, path in roots.items()},
        "train_scene_ids": [list(names) for names in train_scenes],
        "eligible_scene_counts": {name: {str(v): n for v, n in counts.items()}
                                  for name, counts in dataset.eligible_scene_counts().items()},
        "ground_image_budget": args.ground_image_budget, "max_scenes_per_rank": max_scenes, "fixed_views": views,
        "validation": {"protocol": VALIDATION_PROTOCOL, "manifest_sha256": VALIDATION_MANIFEST_SHA256,
                       "limit_per_dataset": 1 if args.smoke else None},
    }
    if args.mix_long_views:
        settings["long_views"] = {"range": list(LONG_VIEW_RANGE), "interval_updates": LONG_VIEW_INTERVAL}
    if rank == 0 and not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    with lock_run(root) if rank == 0 else nullcontext():
        if rank == 0 and not args.resume:
            initialize_from_vggt(model, base)
            write_json(root / "run.json", {"run_id": uuid4().hex, "settings": settings,
                                          "base_checkpoint": {"path": str(base), "sha256": _file_sha256(base)}})
        if world > 1:
            dist.barrier()
        metadata = json.loads((root / "run.json").read_text(encoding="utf-8"))
        # Original run.json files predate the model_version field.
        previous = {"model_version": "v1", **metadata["settings"]}
        if previous != settings:
            missing = object()
            changed = sorted(key for key in previous.keys() | settings.keys()
                             if previous.get(key, missing) != settings.get(key, missing))
            raise ValueError(f"Resume settings differ from run.json: {', '.join(changed)}.")
        figure_file = root / "figure_sequences.json"
        figure_sequences = [None]
        if rank == 0:
            if not figure_file.exists():
                sequences = select_figure_sequences(args.seed, settings["validation"]["limit_per_dataset"])
                write_json(figure_file, {"seed": args.seed, "manifest_sha256": VALIDATION_MANIFEST_SHA256,
                                        "sequences": sequences})
            figure_sequences[0] = json.loads(figure_file.read_text(encoding="utf-8"))["sequences"]
        if world > 1:
            dist.broadcast_object_list(figure_sequences, src=0, device=device)
        _run_updates(args, model, dataset, batches, roots, root, device, recipe, metadata, rank, world, stop, bf16,
                     figure_sequences[0])


def _run_updates(args, model, dataset, batches, roots, root, device, recipe, metadata, rank, world, stop, bf16, figure_sequences):
    model.to(device)
    optimizer, clipping = build_optimizer(model)
    completed, offset = 0, 0
    if args.resume:
        completed, rng, offset = load_resume(root, model, optimizer, run_id=metadata["run_id"], offsets=batches.offsets, world=world)
    if completed > stop:
        raise ValueError(f"The checkpoint already contains {completed} updates, beyond --stop-after {stop}.")
    wrapped = DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "cuda" else None, gradient_as_bucket_view=True,
    ) if world > 1 else model
    wrapped.train()
    if args.resume:
        restore_rng(rng[rank], device)
    else:
        torch.manual_seed(args.seed + rank)
    loader = training_loader(dataset, batches.for_rank(rank, completed, stop), workers=args.workers,
                             pin_memory=device.type == "cuda")
    limit = metadata["settings"]["validation"]["limit_per_dataset"]
    with ExitStack() as stack:
        writer = None
        if rank == 0:
            log = stack.enter_context(open_step_log(root, resume=args.resume, offset=offset))
            writer = stack.enter_context(open_tensorboard(root, resume_step=completed if args.resume else None))
            if args.resume:
                restore_training_event(writer, log, completed, args.log_every)
        # Resume may begin after the epoch update committed and before validation finished.
        if completed and completed % recipe.steps_per_epoch == 0:
            _validate_epoch(model, root, roots, device, recipe, completed, limit, figure_sequences, writer)
        iterator = iter(loader)
        while completed < stop:
            started = perf_counter()
            update = completed + 1
            epoch_end = update % recipe.steps_per_epoch == 0
            scalar_step = training_log_step(update, args.log_every)
            report_step = scalar_step or epoch_end or update == stop
            if report_step and device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            try:
                loading = perf_counter()
                batch = next(iterator)
                data_wait = perf_counter() - loading
                rates = recipe.rates(completed)
                losses, norms = _training_step(wrapped, optimizer, clipping, batch, device, bf16=bf16, rates=rates)
            except Exception:
                # Recover the scheduled IDs even if a worker failed before returning the batch.
                requests = next(iter(batches.for_rank(rank, completed, update)))
                examples = ", ".join(f"{dataset.dataset_at(req.index)} {req.index}" for req in requests)
                print(f"[rank {rank}] Update {update} failed for examples {examples}", file=sys.stderr, flush=True)
                raise
            completed = update
            if report_step:
                report = _step_report(batch, losses, norms, rates, device, started, completed, data_wait_seconds=data_wait)
                if rank == 0:
                    log.write((json.dumps(report, allow_nan=False) + "\n").encode("utf-8"))
                    log.flush()
                    if scalar_step:
                        log_training(writer, report)
                    print(f"Update {completed}/{recipe.total_updates}, V={report['views_per_scene']}, "
                          f"loss={report['losses']['objective']:.6f}", flush=True)
            if epoch_end or completed % args.checkpoint_every == 0 or completed == stop:
                states = _gather(capture_rng(device))
                if rank == 0:
                    writer.flush()
                    save_resume(root, model, optimizer, run_id=metadata["run_id"], completed=completed,
                                next_example=int(batches.offsets[completed]), rng=states, log=log)
                if world > 1:
                    dist.barrier()
            if epoch_end:
                _validate_epoch(model, root, roots, device, recipe, completed, limit, figure_sequences, writer)
        if rank == 0:
            status = "Finished" if completed == recipe.total_updates else "Paused"
            print(f"{status} at update {completed}/{recipe.total_updates}. Checkpoints in {root}", flush=True)


@record
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--megadepth-root", required=True, type=Path)
    parser.add_argument("--kitti-root", required=True, type=Path)
    parser.add_argument("--metropolis-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base-checkpoint", type=Path, help="Vanilla VGGT weights for a new run")
    source.add_argument("--resume", action="store_true", help="Continue from output-dir/resume.pt")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), help="Defaults to BF16 on CUDA and FP32 on CPU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2, help="Loader workers per rank")
    parser.add_argument("--ground-image-budget", type=int, default=32)
    parser.add_argument("--max-scenes-per-rank", type=int)
    view_policy = parser.add_mutually_exclusive_group()
    view_policy.add_argument("--views", type=int, help="Fixed ground view count for capacity probes")
    view_policy.add_argument("--mix-long-views", action="store_true", help="Use 24–32 ground views on one in ten updates")
    parser.add_argument("--megadepth-scene", action="append", help="Restrict training to a native scene for a smoke test")
    parser.add_argument("--kitti-scene", action="append", help="Restrict training to a native scene for a smoke test")
    parser.add_argument("--smoke", action="store_true", help="Six updates across all LR phases, with limited validation")
    parser.add_argument("--stop-after", type=int, help="Pause at this absolute update and save a resumable checkpoint")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    args = parser.parse_args()
    if min(args.log_every, args.checkpoint_every) < 1 or min(args.workers, args.seed) < 0 or args.ground_image_budget < 4:
        parser.error("Log and checkpoint intervals must be positive, workers and seed nonnegative, and image budget at least 4.")
    if args.mix_long_views and (args.smoke or args.ground_image_budget < LONG_VIEW_RANGE[1]):
        parser.error("The long-view mix uses the full schedule and needs a ground-image budget of at least 32. "
                     "Use --stop-after to run a short pilot.")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Run in a GPU allocation or use --device cpu.")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=60))
    try:
        _run(args, device, rank, world)
    except Exception:
        # Graceful NCCL shutdown can block while peers are still waiting for this rank.
        # Surface the original failure and let torchrun terminate the other processes.
        print(f"[rank {rank}] Training failed\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        raise
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
