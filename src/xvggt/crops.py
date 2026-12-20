"""XView3R's centroid-relative satellite crop protocol in native pixels."""

from dataclasses import dataclass
import math

import numpy as np

from .geometry import SquareSatelliteCrop


CAMERA_MARGIN_M = 5.0
CENTRAL_FRACTION = 2 / 3
COLOCATION_TOLERANCE_M = 0.01


class InfeasibleCrop(ValueError):
    """The selected camera positions have no legal crop in the size range."""


@dataclass(frozen=True)
class CropPlan:
    crop: SquareSatelliteCrop
    requested_side_m: float
    centroid_xy: tuple[float, float]  # Native source pixel centres.
    unique_camera_positions: int

    @property
    def effective_side_m(self) -> float:
        return self.crop.native_side_px * self.crop.native_gsd_m_per_px


def _spatial_centres(camera_xy: np.ndarray, gsd: float) -> np.ndarray:
    """Return the centres of connected camera co-location clusters."""
    distances = np.linalg.norm(camera_xy[:, None] - camera_xy[None, :], axis=-1) * gsd
    adjacent = distances <= COLOCATION_TOLERANCE_M + 1e-12
    seen = np.zeros(len(camera_xy), dtype=bool)
    centres = []
    for index in range(len(camera_xy)):
        if seen[index]:
            continue
        seen[index] = True
        queue = [index]
        members = []
        while queue:
            current = queue.pop()
            members.append(current)
            neighbours = np.flatnonzero(adjacent[current] & ~seen)
            seen[neighbours] = True
            queue.extend(neighbours.tolist())
        centres.append(camera_xy[members].mean(axis=0))
    values = np.asarray(centres)
    return values[np.lexsort((values[:, 1], values[:, 0]))]


def plan_centroid_crop(
    camera_xy: np.ndarray, *, source_wh: tuple[int, int], gsd: float,
    side_range_m: tuple[float, float], output_side: int, rng: np.random.Generator,
) -> CropPlan:
    """Draw a physical side uniformly over the feasible union, then a legal integer origin."""
    camera_xy = np.asarray(camera_xy, dtype=np.float64)
    if camera_xy.ndim != 2 or camera_xy.shape[1] != 2 or not len(camera_xy) or not np.isfinite(camera_xy).all():
        raise ValueError("Native camera pixels must be a nonempty finite [V,2] array.")
    minimum, maximum = side_range_m
    if not all(math.isfinite(value) for value in (gsd, minimum, maximum)) or not (gsd > 0 and 0 < minimum <= maximum):
        raise ValueError("Expected positive native GSD and an ordered positive crop range.")
    if min(source_wh) < 1:
        raise ValueError("Source tile dimensions must be positive.")
    centres = _spatial_centres(camera_xy, gsd)
    centroid = centres.mean(axis=0)
    cam_min, cam_max = camera_xy.min(axis=0), camera_xy.max(axis=0)
    lower_m = max(minimum, float((cam_max - cam_min).max()) * gsd + 2 * CAMERA_MARGIN_M)
    margin = math.ceil(CAMERA_MARGIN_M / gsd)
    sides = np.arange(math.ceil(lower_m / gsd), min(math.ceil(maximum / gsd), *source_wh) + 1)
    side = sides[:, None]

    # Intersect the integer origin rectangles for containment, centroid placement, and source bounds.
    centre_low = centroid - side / 2 - side * CENTRAL_FRACTION / 2
    centre_high = centroid - side / 2 + side * CENTRAL_FRACTION / 2
    origin_low = np.maximum(np.ceil(cam_max - (side - margin)), np.ceil(centre_low))
    origin_low = np.maximum(origin_low, 0).astype(int)
    origin_high = np.minimum(np.floor(cam_min - margin), np.floor(centre_high))
    origin_high = np.minimum(origin_high, np.asarray(source_wh) - side).astype(int)
    requested_low = np.maximum(lower_m, (sides - 1) * gsd)
    requested_high = np.minimum(maximum, sides * gsd)
    allowed = (origin_low <= origin_high).all(axis=1) & (requested_low <= requested_high) & (sides >= 2 * margin)
    legal = np.flatnonzero(allowed)
    if not len(legal):
        raise InfeasibleCrop(f"No legal {minimum:g}–{maximum:g} m crop for these {len(camera_xy)} cameras in tile {source_wh}.")

    # Rounding maps each legal integer side to a continuous interval. Weight by its width.
    widths = requested_high[legal] - requested_low[legal]
    index = int(rng.choice(legal, p=widths / widths.sum())) if widths.sum() > 0 else int(legal[0])
    requested = float(rng.uniform(requested_low[index], requested_high[index]))
    origin = tuple(int(rng.integers(a, b + 1)) for a, b in zip(origin_low[index], origin_high[index], strict=True))
    crop = SquareSatelliteCrop(origin, int(sides[index]), gsd, output_side)
    return CropPlan(crop, requested, tuple(float(value) for value in centroid), len(centres))
