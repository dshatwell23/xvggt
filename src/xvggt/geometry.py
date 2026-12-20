"""Satellite crop geometry and analytical targets for the legacy GeoHead."""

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
    *, enu_to_crop: Tensor | None = None,
) -> GeoTransform:
    """Derive the legacy transform from metric poses and crop annotations.

    ``world_to_camera_m`` is `[B,V,3,4]`. ``camera_crop_xy_m`` is the
    annotated `[B,V,2]` east/north offset from the crop centre. ``mean_radius_m``
    is `[B]`, the mean valid point radius already used to normalize the camera-0
    geometry. The legacy UV span is a scalar or `[B]` in metres. An augmented
    crop uses a proper `[B,2,2]` rotation from world XY into crop XY.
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

    # The reference rotation maps the ENU axes into the local camera frame.
    east, north, gravity = rotations[:, 0].unbind(dim=-1)
    if enu_to_crop is not None:
        if enu_to_crop.shape != (batch, 2, 2):
            raise ValueError("The world-to-crop rotation must have shape [B,2,2].")
        eye = torch.eye(2, dtype=enu_to_crop.dtype, device=enu_to_crop.device)
        if not torch.allclose(enu_to_crop @ enu_to_crop.mT, eye.expand_as(enu_to_crop), atol=5e-5, rtol=0):
            raise ValueError("The world-to-crop map must be orthogonal.")
        if (torch.linalg.det(enu_to_crop) <= 0).any():
            raise ValueError("The world-to-crop map must preserve orientation.")
        offsets_m = offsets_m @ enu_to_crop.mT
        east = east * enu_to_crop[:, 0, :1] + north * enu_to_crop[:, 0, 1:]
    translation_m = (camera_crop_xy_m - offsets_m).mean(dim=1)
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


def normalize_ground_geometry(poses: Tensor, points: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return camera-0 poses, point maps, and mean radius in the VGGT training gauge.

    Inputs are `[B,V,3,4]` world-to-camera poses, `[B,V,H,W,3]` ENU points,
    and a boolean `[B,V,H,W]` depth mask. The radius is computed before division.
    """
    rotation, translation = poses[..., :3], poses[..., 3:4]
    reference = rotation[:, :1]
    local_rotation = rotation @ reference.mT
    local_translation = translation - local_rotation @ translation[:, :1]
    local_points = points @ reference[:, :, None].mT + translation[:, :1, None].mT
    local_points = torch.where(valid[..., None], local_points, 0.0)
    radius = local_points.norm(dim=-1).sum(dim=(1, 2, 3)) / valid.sum(dim=(1, 2, 3))
    if not torch.isfinite(radius).all() or (radius <= 1e-8).any():
        raise ValueError("VGGT normalization needs finite valid points with a positive mean camera-0 radius.")
    local_poses = torch.cat((local_rotation, local_translation / radius[:, None, None, None]), dim=-1)
    return local_poses, local_points / radius[:, None, None, None, None], radius
