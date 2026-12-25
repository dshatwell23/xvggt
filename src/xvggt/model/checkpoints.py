"""Strict loading for trained X-VGGT and vanilla VGGT initialization."""

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor, nn

from .network import XVGGT


def _read_checkpoint(path: str | Path) -> tuple[str, dict[str, Tensor]]:
    """Read model tensors from a plain state dict or the original trainer archive."""
    # Map the archive so unused optimizer slots do not occupy process memory.
    archive = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(archive, Mapping):
        raise ValueError("Expected a checkpoint mapping.")
    state = archive.get("model", archive)
    if not isinstance(state, Mapping) or not state or any(
        not isinstance(key, str) or not isinstance(value, Tensor) for key, value in state.items()
    ):
        raise ValueError("Expected a non-empty model state dict containing only named tensors.")
    if all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    detected = "v2" if any(key.startswith("geo_head.gsd_embedding.") for key in state) else "v1"
    if archive.get("model_version", detected) != detected:
        raise ValueError("Checkpoint model_version disagrees with the satellite GSD parameters.")
    return detected, dict(state)


def read_model_state(path: str | Path) -> dict[str, Tensor]:
    return _read_checkpoint(path)[1]


def load_model(path: str | Path) -> XVGGT:
    """Build the matching model for a trained archive or plain state dict."""
    version, state = _read_checkpoint(path)
    model = XVGGT(version=version)
    load_model_state(model, state)
    return model


def load_trained_weights(model: XVGGT, path: str | Path) -> None:
    """Load a complete X-VGGT model, refusing missing or incompatible tensors."""
    load_model_state(model, read_model_state(path))


def load_model_state(model: nn.Module, state: Mapping[str, Tensor]) -> None:
    """Validate keys and shapes before updating the module in place."""
    expected = model.state_dict()
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    mismatched = [
        f"{key}: expected {tuple(expected[key].shape)}, got {tuple(state[key].shape)}"
        for key in sorted(state.keys() & expected.keys())
        if expected[key].shape != state[key].shape
    ]
    if missing or unexpected or mismatched:
        raise RuntimeError(
            "Checkpoint does not match the model. "
            f"Missing ({len(missing)}): {missing[:8]}. "
            f"Unexpected ({len(unexpected)}): {unexpected[:8]}. "
            f"Shape mismatches ({len(mismatched)}): {mismatched[:8]}."
        )
    model.load_state_dict(state, strict=True)


def initialize_from_vggt(model: XVGGT, path: str | Path) -> None:
    """Load shared VGGT weights and apply the historical GeoHead warm start."""
    vanilla = read_model_state(path)
    fresh = {
        key: value
        for key, value in model.state_dict().items()
        if key.startswith("geo_head.") or key in ("aggregator.sat_camera_token", "aggregator.sat_register_token")
    }
    overlap = sorted(vanilla.keys() & fresh.keys())
    if overlap:
        raise RuntimeError(f"Expected vanilla VGGT weights, got X-VGGT tensors: {overlap[:8]}.")
    shared = {key: value for key, value in vanilla.items() if not key.startswith(("depth_head.", "track_head."))}
    load_model_state(model, {**shared, **fresh})

    camera = model.camera_head.state_dict()
    geo = model.geo_head.state_dict()
    # The learning target has eight components instead of CameraHead's nine.
    for key in geo:
        if key == "empty_pose_tokens":
            geo[key] = camera[key][..., :8]
        elif key == "embed_pose.weight":
            geo[key] = camera[key][:, :8]
        elif not key.startswith(("pose_branch.fc2.", "gsd_embedding.")):
            geo[key] = camera[key]
    load_model_state(model.geo_head, geo)
