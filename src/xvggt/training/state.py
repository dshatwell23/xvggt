"""Durable training state, epoch results, and checkpoint selection."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..evaluate import _write_reports
from ..model.checkpoints import load_model_state


@contextmanager
def lock_run(directory: Path):
    with (directory / ".train.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another training process owns {directory}.") from None
        yield


def write_json(path: Path, content: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def capture_rng(device: torch.device) -> dict:
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state: dict, device: torch.device) -> None:
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def save_resume(directory: Path, model, optimizer, *, run_id: str, completed: int, next_example: int, rng: list, log) -> None:
    log.flush()
    os.fsync(log.fileno())
    with (directory / ".resume.pt.tmp").open("wb") as stream:
        torch.save({
            "version": 1, "model_version": model.version, "run_id": run_id, "completed_updates": completed,
            "next_example": next_example, "log_offset": log.tell(),
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng,
        }, stream)
        stream.flush()
        os.fsync(stream.fileno())
    (directory / ".resume.pt.tmp").replace(directory / "resume.pt")


def load_resume(directory: Path, model, optimizer, *, run_id: str, offsets, world: int) -> tuple[int, list, int]:
    state = torch.load(directory / "resume.pt", map_location="cpu", mmap=True, weights_only=True)
    if state["version"] != 1 or state["run_id"] != run_id:
        raise ValueError("The resume file does not belong to this training run.")
    if state.get("model_version", "v1") != model.version:
        raise ValueError("Resume checkpoint and requested model versions differ.")
    step = state["completed_updates"]
    if not 1 <= step < len(offsets) or state["next_example"] != offsets[step] or len(state["rng"]) != world:
        raise ValueError("Resume state has an inconsistent update, request cursor, or rank count.")
    if [group["name"] for group in optimizer.param_groups] != [group["name"] for group in state["optimizer"]["param_groups"]]:
        raise ValueError("Resume optimizer groups differ from the model's groups.")
    load_model_state(model, state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return step, state["rng"], state["log_offset"]


@contextmanager
def open_step_log(directory: Path, *, resume: bool, offset: int):
    with (directory / "steps.jsonl").open("r+b" if resume else "xb") as log:
        if resume:
            if not 0 <= offset <= log.seek(0, os.SEEK_END):
                raise ValueError("The step log is shorter than its committed checkpoint offset.")
            log.seek(offset)
            log.truncate()
        yield log


def epoch_directory(directory: Path, epoch: int) -> Path:
    return directory / "epochs" / f"epoch-{epoch:04d}"


def publish_epoch(directory: Path, model, epoch: int, step: int, rows: list[dict], summary: dict) -> None:
    target = epoch_directory(directory, epoch)
    target.parent.mkdir(exist_ok=True)
    checkpoint = str((target / "model.pt").relative_to(directory))
    summary.update(model_version=model.version, epoch=epoch, completed_updates=step, weights=checkpoint)
    with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        _write_reports(staged, rows, summary)
        torch.save({"model_version": model.version, "model": model.state_dict()}, staged / "model.pt")
        staged.rename(target)


def refresh_checkpoint_pointers(directory: Path, *, through_epoch: int, final_epoch: int) -> None:
    candidates = []
    for epoch in range(1, through_epoch + 1):
        entry = json.loads((epoch_directory(directory, epoch) / "summary.json").read_text(encoding="utf-8"))
        pointer = {key: entry[key] for key in ("epoch", "completed_updates", "selection_score_m", "weights")}
        score = pointer["selection_score_m"]
        if entry["complete_validation"] and score is not None:
            candidates.append(pointer)
        if epoch == final_epoch:
            write_json(directory / "final.json", pointer)
    if candidates:
        best = min(candidates, key=lambda entry: (entry["selection_score_m"], entry["epoch"]))
        write_json(directory / "best.json", best)
