"""The original zero-LR staging, with a clock measured in optimizer updates."""

from dataclasses import dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class Schedule:
    epochs: int = 20
    steps_per_epoch: int = 4000
    warmup: int = 4000
    top_start: int = 8000
    pretrained_start: int = 32000

    def __post_init__(self) -> None:
        if not (self.epochs > 0 and self.steps_per_epoch > 0 and self.warmup > 0
                and 0 <= self.top_start <= self.pretrained_start < self.total_updates - self.warmup - 1):
            raise ValueError("The schedule must fit all warmups and a cosine decay before the final update.")

    @property
    def total_updates(self) -> int:
        return self.epochs * self.steps_per_epoch

    def rates(self, completed: int) -> dict[str, float]:
        """Return LRs for the next update. The last actual update uses the end rates."""
        if not 0 <= completed <= self.total_updates:
            raise ValueError(f"Invalid completed update count {completed}.")
        groups = {
            "geo_head": (0, 5e-5),
            "satellite_tokens": (0, 2e-5),
            "top_global_blocks": (self.top_start, 3e-6),
            "reconstruction_heads": (self.pretrained_start, 1e-5),
            "remaining_pretrained": (self.pretrained_start, 3e-6),
        }
        rates = {}
        last = self.total_updates - 1
        for name, (start, peak) in groups.items():
            peak_step = start + self.warmup
            if completed <= peak_step:
                rates[name] = peak * (max(0, completed - start) / self.warmup)
            else:
                progress = (min(completed, last) - peak_step) / (last - peak_step)
                rates[name] = peak * (0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2)
        return rates


REFERENCE = Schedule()
SMOKE = Schedule(epochs=3, steps_per_epoch=2, warmup=1, top_start=1, pretrained_start=3)
SATELLITE_TOKENS = {"sat_camera_token", "sat_register_token"}
TOP_GLOBAL_BLOCKS = tuple(f"global_blocks.{index}." for index in range(20, 24))
CLIP_FAMILIES = ("aggregator", "camera_head", "point_head", "geo_head")


def build_optimizer(model: nn.Module) -> tuple[torch.optim.AdamW, dict[str, list[nn.Parameter]]]:
    """Assign every trainable parameter to one LR group and one clipping family."""
    groups = {name: [] for name in REFERENCE.rates(0)}
    clipping = {name: [] for name in CLIP_FAMILIES}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        family, _, key = name.partition(".")
        clipping[family].append(parameter)
        if family == "geo_head":
            group = "geo_head"
        elif family in ("camera_head", "point_head"):
            group = "reconstruction_heads"
        elif key in SATELLITE_TOKENS:
            group = "satellite_tokens"
        elif key.startswith(TOP_GLOBAL_BLOCKS):
            group = "top_global_blocks"
        else:
            group = "remaining_pretrained"
        groups[group].append(parameter)
    optimizer = torch.optim.AdamW(
        [{"name": name, "params": params} for name, params in groups.items() if params],
        lr=0.0, weight_decay=0.05,
    )
    return optimizer, clipping
