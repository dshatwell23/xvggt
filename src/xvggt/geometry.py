"""North-up satellite crop geometry and analytical targets for the legacy GeoHead."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .model.projection import GeoTransform, gravity_aligned_reference


@dataclass(frozen=True)
class SquareSatelliteCrop:
    """A square native raster window and its resized output lattice."""

    origin_xy: tuple[int, int]  # Column and row of the top-left native pixel.
    native_side_px: int
    native_gsd_m_per_px: float
    output_side_px: int

    def __post_init__(self) -> None:
        if self.native_side_px < 1 or self.output_side_px < 2:
            raise ValueError("Expected a nonempty native crop and at least two output pixels per side.")
        if not math.isfinite(self.native_gsd_m_per_px) or self.native_gsd_m_per_px <= 0:
            raise ValueError("Native metres per pixel must be finite and positive.")

    @property
    def output_gsd_m_per_px(self) -> float:
        """Metres per output pixel with the physical crop footprint preserved."""
        return self.native_gsd_m_per_px * self.native_side_px / self.output_side_px

    @property
    def legacy_uv_span_m(self) -> float:
        """Distance between the outer output pixel centres, where legacy UV is 0 or 1."""
        return (self.output_side_px - 1) * self.output_gsd_m_per_px

    def source_pixels_to_metric(self, pixels: Tensor) -> Tensor:
        """Map native tile pixel centres `[...,2]` to crop-centred east/north metres."""
        if not pixels.is_floating_point():
            raise TypeError("Source pixel coordinates must be floating-point.")
        centre = pixels.new_tensor(self.origin_xy) + (self.native_side_px - 1) / 2
        east, south = (pixels - centre).unbind(dim=-1)
        return torch.stack((east, -south), dim=-1) * self.native_gsd_m_per_px

    def legacy_uv_to_output_pixels(self, uv: Tensor) -> Tensor:
        """Map normalized y-up UVs to y-down output pixel centres without clipping."""
        u, v = uv.unbind(dim=-1)
        return torch.stack((u, 1 - v), dim=-1) * (self.output_side_px - 1)


def analytical_geo_transform(
    world_to_camera_m: Tensor,
    camera_crop_xy_m: Tensor,
    mean_radius_m: Tensor,
    legacy_uv_span_m: Tensor | float,
) -> GeoTransform:
    """Derive the legacy transform from metric ENU poses and north-up map annotations.

    ``world_to_camera_m`` is `[B,V,3,4]`. ``camera_crop_xy_m`` is the
    annotated `[B,V,2]` east/north offset from the crop centre. ``mean_radius_m``
    is `[B]`, the mean valid point radius already used to normalize the camera-0
    geometry. The legacy UV span is a scalar or `[B]` in metres.
    """
    if world_to_camera_m.ndim != 4 or world_to_camera_m.shape[-2:] != (3, 4):
        raise ValueError("World-to-camera poses must have shape [B,V,3,4].")
    batch, views = world_to_camera_m.shape[:2]
    if min(batch, views) < 1 or camera_crop_xy_m.shape != (batch, views, 2):
        raise ValueError("Expected nonempty camera annotations with shape [B,V,2] matching the poses.")
    if mean_radius_m.shape != (batch,):
        raise ValueError("Expected one mean point radius per scene.")
    span_m = torch.as_tensor(legacy_uv_span_m, dtype=world_to_camera_m.dtype, device=world_to_camera_m.device)
    if span_m.ndim != 0 and span_m.shape != (batch,):
        raise ValueError("Expected a scalar or one legacy UV span per scene.")
    if not all(torch.isfinite(value).all() for value in (world_to_camera_m, camera_crop_xy_m, mean_radius_m, span_m)):
        raise ValueError("Analytical georeferencing requires finite poses, annotations, radii, and UV spans.")
    if (mean_radius_m <= 0).any() or (span_m <= 0).any():
        raise ValueError("Mean point radii and legacy UV spans must be positive.")

    rotations = world_to_camera_m[..., :3]
    centres_m = -(rotations.transpose(-1, -2) @ world_to_camera_m[..., 3:4]).squeeze(-1)
    offsets_m = centres_m[..., :2] - centres_m[:, :1, :2]
    translation_m = (camera_crop_xy_m - offsets_m).mean(dim=1)

    # The reference rotation maps the ENU axes into the local camera frame.
    east, _, gravity = rotations[:, 0].unbind(dim=-1)
    up, base_x = gravity_aligned_reference(gravity)
    base_y = torch.cross(up, base_x, dim=-1)
    # The legacy yaw rotates the basis axes. Its x axis must point east.
    cosine = (east * base_x).sum(dim=-1)
    sine = (east * base_y).sum(dim=-1)
    yaw = normalize(torch.stack((cosine, sine), dim=-1), dim=-1)
    return GeoTransform(
        gravity=gravity,
        yaw=yaw,
        log_scale=(mean_radius_m / span_m).log()[:, None],
        translation=0.5 + translation_m / span_m[..., None],
    )
