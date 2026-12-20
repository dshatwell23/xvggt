"""Original camera-0 to satellite UV geometry."""

# Based on the CrossView3D X-VGGT projector. See _vggt/LICENSE.txt.

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class GeoTransform:
    """Per-scene transform in the original normalized, y-up UV convention."""

    gravity: Tensor  # [B,3] local up direction
    yaw: Tensor  # [B,2] cosine and sine of the horizontal basis rotation
    log_scale: Tensor  # [B,1] log UV units per local 3D unit
    translation: Tensor  # [B,2] UV position of the local origin

    @classmethod
    def from_raw(cls, raw: Tensor) -> "GeoTransform":
        """Activate the four components of the GeoHead readout `[B,8]`."""
        return cls(_normalize(raw[:, :3]), _normalize(raw[:, 3:5]), raw[:, 5:6], raw[:, 6:8])

    @property
    def parameters(self) -> Tensor:
        """Return the activated parameters `[B,8]` in checkpoint order."""
        return torch.cat((self.gravity, self.yaw, self.log_scale, self.translation), dim=-1)


def project_to_satellite(points: Tensor, transform: GeoTransform) -> Tensor:
    """Project camera-0 points `[B,...,3]` into unclipped y-up satellite UVs."""
    up, base_x = gravity_aligned_reference(transform.gravity)
    cosine, sine = transform.yaw[:, :1], transform.yaw[:, 1:]
    axis_x = _normalize(base_x * cosine + torch.cross(up, base_x, dim=-1) * sine)
    axis_y = _normalize(torch.cross(up, axis_x, dim=-1))
    basis = torch.stack((axis_x, axis_y, up), dim=1)  # [B,3,3], axes as rows

    flat_points = points.reshape(points.shape[0], -1, 3)
    plane = torch.bmm(flat_points, basis.transpose(1, 2))[..., :2]
    scale = transform.log_scale.exp().to(dtype=plane.dtype)
    uv = plane * scale[:, None, :] + transform.translation[:, None, :]
    return uv.reshape(*points.shape[:-1], 2)


def gravity_aligned_reference(gravity: Tensor) -> tuple[Tensor, Tensor]:
    """Return the legacy projector's up direction and zero-yaw horizontal axis."""
    up = _normalize(gravity)
    ref_x = up.new_tensor((1.0, 0.0, 0.0))
    ref_y = up.new_tensor((0.0, 1.0, 0.0))
    horizontal_x = ref_x - (ref_x * up).sum(dim=-1, keepdim=True) * up
    horizontal_y = ref_y - (ref_y * up).sum(dim=-1, keepdim=True) * up
    base_x = _normalize(torch.where(horizontal_x.norm(dim=-1, keepdim=True) < 1e-3, horizontal_y, horizontal_x))
    return up, base_x


def _normalize(direction: Tensor) -> Tensor:
    return direction / (direction.norm(dim=-1, keepdim=True) + 1e-6)
