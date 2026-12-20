"""Replayable XView3R image and geometry augmentations for training."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


_QUARTER_TURNS = np.asarray((
    ((1, 0), (0, 1)), ((0, -1), (1, 0)), ((-1, 0), (0, -1)), ((0, 1), (-1, 0)),
), dtype=np.float32)


@dataclass(frozen=True)
class SatelliteAugmentation:
    horizontal_flip: bool = False
    rot90_k: int = 0
    color_jitter: bool = False

    def matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the 2D raster map M and 3D ENU world map A, as column-vector matrices."""
        reflection = np.diag(np.array([-1 if self.horizontal_flip else 1, 1], dtype=np.float32))
        quarter_turn = _QUARTER_TURNS[self.rot90_k]
        world = np.eye(3, dtype=np.float32)
        world[:2, :2] = quarter_turn.T @ reflection
        return quarter_turn @ reflection, world

    def apply_raster(self, crop: np.ndarray) -> np.ndarray:
        """Flip, then apply counterclockwise quarter turns in raster space."""
        if self.horizontal_flip:
            crop = crop[:, ::-1]
        return np.ascontiguousarray(np.rot90(crop, self.rot90_k))


def sample_satellite_augmentation(seed: int) -> SatelliteAugmentation:
    rng = np.random.default_rng(np.random.SeedSequence((seed, 0x53415441)))
    return SatelliteAugmentation(bool(rng.random() < 0.5), int(rng.integers(4)), bool(rng.random() < 0.5))


def augment_ground_poses(cameras_to_world: np.ndarray, augmentation: SatelliteAugmentation) -> np.ndarray:
    """Apply the paired ENU transform and camera reflection to [V,3,4] camera poses."""
    _, world = augmentation.matrices()
    camera = np.diag(np.array([-1 if augmentation.horizontal_flip else 1, 1, 1], dtype=np.float32))
    centre = cameras_to_world[..., 3]
    pivot = centre.mean(axis=0)
    rotated_centres = (centre - pivot) @ world.T + pivot
    rotated_axes = world @ cameras_to_world[..., :3] @ camera
    return np.concatenate((rotated_axes, rotated_centres[..., None]), axis=-1)


def _seeded_color(image: Tensor, operation, seed: int) -> Tensor:
    # The transforms use the CPU generator. Restore its state after each call.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return operation(image)


def augment_ground_colors(images: Tensor, seed: int) -> Tensor:
    """Use VGGT's shared or per-view color jitter and optional greyscale."""
    from torchvision import transforms

    rng = np.random.default_rng(seed)
    operation = transforms.Compose([
        transforms.RandomApply([transforms.ColorJitter(0.5, 0.5, 0.5, 0.1)], p=0.9),
        transforms.RandomGrayscale(p=0.05),
    ])
    if rng.random() > 0.3:
        return _seeded_color(images, operation, int(rng.integers(2**31)))
    return torch.stack([_seeded_color(view, operation, int(rng.integers(2**31))) for view in images])


def augment_satellite_colors(image: Tensor, augmentation: SatelliteAugmentation, seed: int) -> Tensor:
    if not augmentation.color_jitter:
        return image
    from torchvision import transforms

    color_seed = int(np.random.SeedSequence((seed, 0x434A4954)).generate_state(1)[0])
    return _seeded_color(image, transforms.ColorJitter(0.2, 0.2, 0.2, 0.1), color_seed)
