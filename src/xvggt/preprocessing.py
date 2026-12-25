"""Shared XView3R/VGGT preprocessing for calibrated RGB and depth."""

import cv2
import numpy as np
from PIL import Image


def preprocess_ground_view(
    rgb: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, target_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crop and resize aligned RGB, camera-Z depth, and OpenCV intrinsics."""
    rgb, depth, intrinsics, _ = prepare_ground_image(rgb, depth, intrinsics, target_hw)
    return rgb, depth, intrinsics


def prepare_ground_image(
    rgb: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, target_hw: tuple[int, int],
    *, rng: np.random.Generator | None = None, horizontal_flip: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return calibrated inputs without a sky mask."""
    return prepare_ground_with_mask(rgb, depth, intrinsics, target_hw, rng=rng, horizontal_flip=horizontal_flip)[:4]


def prepare_ground_with_mask(
    rgb: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, target_hw: tuple[int, int],
    *, rng: np.random.Generator | None = None, horizontal_flip: bool = False,
    non_sky: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply the same geometry to RGB, depth, intrinsics and optional non-sky evidence.

    A supplied generator enables the XView3R training crop and resize jitter.
    """
    if rgb.shape != (*depth.shape, 3) or depth.ndim != 2 or intrinsics.shape != (3, 3):
        raise ValueError("Ground RGB, depth, and intrinsics have incompatible shapes.")
    intrinsics = intrinsics.astype(np.float32, copy=True)
    if not np.isfinite(intrinsics).all() or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0:
        raise ValueError("Ground intrinsics must be finite with positive focal lengths.")
    if non_sky is not None and non_sky.shape != depth.shape:
        raise ValueError("Ground image and sky mask dimensions disagree.")
    if horizontal_flip:
        if non_sky is not None:
            non_sky = non_sky[:, ::-1]
        rgb, depth = rgb[:, ::-1], depth[:, ::-1]
        intrinsics[0, 2] = rgb.shape[1] - 1 - intrinsics[0, 2]

    source_hw = np.asarray(depth.shape)
    crop_hw = source_hw
    if rng is not None:
        crop_hw = np.floor(source_hw * np.minimum(rng.uniform(0.8, 1.2, size=2), 1.0)).astype(int)
    principal_yx = intrinsics[[1, 0], 2].astype(np.float64)
    half_hw = np.floor(np.minimum(crop_hw / 2, np.minimum(principal_yx, source_hw - principal_yx))).astype(int)
    if np.any(half_hw <= 0):
        raise ValueError("Ground principal point leaves an empty source crop.")
    top, left = np.floor(principal_yx).astype(int) - half_hw
    height, width = 2 * half_hw
    rgb = rgb[top:top + height, left:left + width]
    depth = depth[top:top + height, left:left + width]
    if non_sky is not None:
        non_sky = non_sky[top:top + height, left:left + width]
    intrinsics[0, 2] -= left
    intrinsics[1, 2] -= top

    safe_bound = 4.0
    if rng is not None:
        safe_bound += rng.triangular(0.0, 0.0, 0.3) * max(target_hw)
    scale = np.max((np.asarray(target_hw) + safe_bound) / (height, width))
    resized_wh = tuple(np.floor(np.asarray((width, height)) * scale).astype(int))
    resampling = Image.Resampling.LANCZOS if scale < 1.0 else Image.Resampling.BICUBIC
    rgb = np.asarray(Image.fromarray(rgb).resize(resized_wh, resample=resampling))
    depth = cv2.resize(depth, resized_wh, interpolation=cv2.INTER_NEAREST)
    if non_sky is not None:
        non_sky = cv2.resize(non_sky, resized_wh, interpolation=cv2.INTER_LINEAR)
    intrinsics[:2, 2] += 0.5
    intrinsics[:2] *= np.max(np.asarray(depth.shape) / (height, width))
    intrinsics[:2, 2] -= 0.5

    # Extract the strict target around the resized principal point. Zero depth
    # in any padded pixels keeps padding out of geometric supervision.
    principal_yx = intrinsics[[1, 0], 2].astype(np.float64)
    top, left = (np.floor(principal_yx) - np.floor(np.minimum(np.asarray(target_hw) / 2, principal_yx))).astype(int)
    target_h, target_w = target_hw
    rgb = rgb[top:top + target_h, left:left + target_w]
    depth = depth[top:top + target_h, left:left + target_w]
    intrinsics[0, 2] -= left
    intrinsics[1, 2] -= top
    content = np.ones(depth.shape, dtype=bool)
    pad = ((0, target_h - depth.shape[0]), (0, target_w - depth.shape[1]))
    if non_sky is not None:
        non_sky = np.pad(non_sky[top:top + target_h, left:left + target_w] > 0, pad)
    return np.pad(rgb, (*pad, (0, 0))), np.pad(depth, pad), intrinsics, np.pad(content, pad), non_sky
