"""TensorBoard scalars derived from the trainer's existing numeric reports."""

from collections import deque
import json
from pathlib import Path

from ..validation import VALIDATION_ERRORS, aggregate_validation_errors


def open_tensorboard(directory: Path, *, resume_step: int | None):
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(log_dir=str(directory / "tensorboard"), purge_step=resume_step)


def training_log_step(step: int, interval: int) -> bool:
    return step == 1 or (step > 0 and step % interval == 0)


def log_training(writer, report: dict) -> None:
    step = report["completed_updates"]
    ranks = report["ranks"]
    scalars = {
        "train/loss_total": report["losses"]["objective"],
        **{f"train/{key}": value for key, value in report["losses"].items() if key != "objective"},
        **{f"optimization/learning_rate/{key}": value for key, value in report["learning_rates"].items()},
        **{f"optimization/gradient_norm/{key}": value for key, value in report["gradient_norms_before_clipping"].items()},
        "performance/update_time_s": max(rank["seconds"] for rank in ranks),
        "performance/scenes_per_second": report["global_scenes_per_second"],
    }
    if "data_wait_seconds" in ranks[0]:
        scalars["performance/data_wait_s"] = max(rank["data_wait_seconds"] for rank in ranks)
    for kind in ("allocated", "reserved"):
        key = f"peak_{kind}_bytes"
        if key in ranks[0]:
            scalars[f"performance/gpu_memory_{kind}_gib"] = max(rank[key] for rank in ranks) / 1024**3
    for name, value in scalars.items():
        writer.add_scalar(name, value, step)


def restore_training_event(writer, log, step: int, interval: int) -> None:
    """Rewrite the checkpoint step after TensorBoard drops events at and beyond it."""
    if training_log_step(step, interval):
        log.seek(0)
        last = deque(log, maxlen=1)
        if last:
            report = json.loads(last[0])
            if report["completed_updates"] == step:
                log_training(writer, report)


def log_validation(writer, summary: dict, step: int) -> None:
    datasets = summary["datasets"]
    groups = {name: entry["metrics"] for name, entry in datasets.items()}
    groups["aggregate"] = aggregate_validation_errors(datasets)
    for name, metrics in groups.items():
        for metric in VALIDATION_ERRORS:
            value = metrics.get(metric)
            if value is not None:
                writer.add_scalar(f"validation/{name}/{metric}", value, step)
    writer.flush()
