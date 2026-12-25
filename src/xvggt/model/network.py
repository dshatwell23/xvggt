"""Standalone forward pass for the two direct-regression versions of X-VGGT."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ._vggt.heads.camera_head import CameraHead
from ._vggt.heads.dpt_head import DPTHead
from ._vggt.utils.pose_enc import pose_encoding_to_extri_intri
from .aggregator import JointAggregator
from .geo_head import GeoHead, camera_up_prior
from .projection import GeoTransform, project_to_satellite


POINT_HEAD_IMAGES_PER_TRAINING_CHUNK = 8


@dataclass(frozen=True)
class XVGGTOutput:
    """Per-view camera and point predictions, plus per-scene geo transforms."""

    camera_pose_stages: tuple[Tensor, ...]  # [B,V,9] per stage
    world_to_camera: Tensor  # [B,V,3,4] OpenCV extrinsics in the camera-0 gauge
    intrinsics: Tensor  # [B,V,3,3] in input pixels
    camera_centers: Tensor  # [B,V,3] in the camera-0 gauge
    world_points: Tensor  # [B,V,H,W,3] in the camera-0 gauge
    point_confidence: Tensor  # [B,V,H,W]
    geo_stages: tuple[GeoTransform, ...]
    camera_uv: Tensor  # [B,V,2], normalized and y-up
    point_uv: Tensor  # [B,V,H,W,2], normalized and y-up
    version: str = "v1"

    @property
    def camera_pose(self) -> Tensor:
        return self.camera_pose_stages[-1]

    @property
    def geo_transform(self) -> GeoTransform:
        return self.geo_stages[-1]


class XVGGT(nn.Module):
    """Infer 3D ground geometry and register it to a single satellite crop."""

    def __init__(self, *, image_size: int = 518, version: str = "v1") -> None:
        super().__init__()
        if image_size <= 0 or image_size % 14:
            raise ValueError("Image size must be a positive multiple of the patch size (14).")
        if version not in ("v1", "v2"):
            raise ValueError(f"Unknown X-VGGT version {version!r}.")
        self.version = version
        self.image_size = image_size
        self.aggregator = JointAggregator(image_size)
        head_dim = 2 * self.aggregator.camera_token.shape[-1]
        self.camera_head = CameraHead(dim_in=head_dim)
        self.point_head = DPTHead(dim_in=head_dim, output_dim=4, activation="inv_log", conf_activation="expp1")
        self.geo_head = GeoHead(dim_in=head_dim, version=version)

    def forward(self, ground: Tensor, satellite: Tensor, satellite_gsd: Tensor | None = None) -> XVGGTOutput:
        """RGB in [0,1]. v2 requires [B] metres per pixel of the resized satellite raster."""
        expected = (3, self.image_size, self.image_size)
        if ground.ndim != 5 or ground.shape[2:] != expected or min(ground.shape[:2]) < 1:
            raise ValueError(f"Expected non-empty ground RGB [B,V,3,H,W] with H=W={self.image_size}, got {tuple(ground.shape)}.")
        if satellite.shape != (ground.shape[0], *expected):
            raise ValueError(f"Expected satellite RGB matching the ground batch, got {tuple(satellite.shape)}.")

        log_gsd = None
        if self.version == "v2":
            if not isinstance(satellite_gsd, Tensor) or satellite_gsd.shape != (ground.shape[0],):
                raise ValueError("v2 requires satellite_gsd with shape [B] in metres per resized pixel.")
            gsd = satellite_gsd.to(device=ground.device, dtype=torch.float32)
            if not (torch.isfinite(gsd) & (gsd > 0)).all():
                raise ValueError("satellite_gsd must be finite and positive.")
            # Normalize pixel-centre spacing relative to a 200 m crop at 518 px.
            log_gsd = (gsd * (self.image_size / (self.image_size - 1)) / (200.0 / 517)).log()

        layers = self.aggregator(torch.cat((ground, satellite[:, None]), dim=1))
        ground_layers = [layer[:, :-1] for layer in layers]
        # The original forward disables CUDA autocast for the reconstruction heads.
        with torch.autocast(device_type=ground.device.type, enabled=False):
            camera_stages = tuple(self.camera_head(ground_layers))
            checkpoint_points = self.training and torch.is_grad_enabled()
            # The DPT head chunks along the view axis but allocates features for every scene in each chunk.
            point_views_per_chunk = max(1, POINT_HEAD_IMAGES_PER_TRAINING_CHUNK // ground.shape[0]) if checkpoint_points else 8
            points, confidence = self.point_head(
                ground_layers, images=ground, patch_start_idx=self.aggregator.patch_start_idx,
                frames_chunk_size=point_views_per_chunk, checkpoint_chunks=checkpoint_points,
            )

        extrinsics, intrinsics = pose_encoding_to_extri_intri(camera_stages[-1], ground.shape[-2:])
        prior = camera_up_prior(extrinsics) if self.version == "v2" else None
        geo_stages = self.geo_head(layers[-1], prior=prior, log_gsd=log_gsd)
        point_uv = project_to_satellite(points, geo_stages[-1])
        rotation, translation = extrinsics[..., :3], extrinsics[..., 3:4]
        centers = -(rotation.transpose(-1, -2) @ translation).squeeze(-1)
        return XVGGTOutput(
            version=self.version,
            camera_pose_stages=camera_stages,
            world_to_camera=extrinsics,
            intrinsics=intrinsics,
            camera_centers=centers,
            world_points=points,
            point_confidence=confidence,
            geo_stages=geo_stages,
            camera_uv=project_to_satellite(centers, geo_stages[-1]),
            point_uv=point_uv,
        )
