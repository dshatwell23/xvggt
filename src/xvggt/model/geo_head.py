"""Four-stage direct regression from the satellite camera token."""

# Based on the CrossView3D GeoHead. See _vggt/LICENSE.txt.

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._vggt.layers.block import Block
from ._vggt.layers.mlp import Mlp
from .projection import GeoTransform


def camera_up_prior(extrinsics: Tensor) -> Tensor:
    """Average image-up in the shared local frame, detached from CameraHead."""
    # R^T @ (0,-1,0) is the negated second row of each world-to-camera rotation.
    up = -extrinsics.detach().float()[:, :, 1, :3]
    mean = up.mean(dim=1)
    return F.normalize(torch.where(mean.norm(dim=-1, keepdim=True) > 1e-8, mean, up[:, 0]), dim=-1)


class GeoHead(nn.Module):
    """Refine one local-to-UV transform using ground and satellite camera tokens."""

    def __init__(self, dim_in: int, *, version: str = "v1") -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            *(Block(dim=dim_in, num_heads=16, mlp_ratio=4, init_values=0.01) for _ in range(4))
        )
        self.token_norm = nn.LayerNorm(dim_in)
        self.trunk_norm = nn.LayerNorm(dim_in)
        self.empty_pose_tokens = nn.Parameter(torch.zeros(1, 1, 8))
        self.embed_pose = nn.Linear(8, dim_in)
        self.poseLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim_in, 3 * dim_in))
        self.adaln_norm = nn.LayerNorm(dim_in, elementwise_affine=False, eps=1e-6)
        self.pose_branch = Mlp(in_features=dim_in, hidden_features=dim_in // 2, out_features=8, drop=0)

        self.gsd_embedding = None
        if version == "v2":
            self.gsd_embedding = nn.Sequential(nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, dim_in))
            # Start with an unchanged satellite token and exactly the camera-up prior.
            with torch.no_grad():
                self.gsd_embedding[-1].weight.zero_()
                self.gsd_embedding[-1].bias.zero_()
                self.pose_branch.fc2.weight[:3].zero_()
                self.pose_branch.fc2.bias[:3].zero_()

    def forward(
        self, joint_tokens: Tensor, *, prior: Tensor | None = None, log_gsd: Tensor | None = None,
    ) -> tuple[GeoTransform, ...]:
        """Read token zero from each view in `[B,S,P,2C]` and refine the map."""
        camera_tokens = self.token_norm(joint_tokens[:, :, 0])  # [B,S,2C]
        if self.gsd_embedding is not None:
            if prior is None or log_gsd is None:
                raise ValueError("v2 requires a camera-up prior and log GSD.")
            offset = self.gsd_embedding(log_gsd[:, None]).to(camera_tokens.dtype)
            camera_tokens = torch.cat((camera_tokens[:, :-1], camera_tokens[:, -1:] + offset[:, None]), dim=1)
        previous = None
        stages = []
        for _ in range(4):
            # Both versions detach the conditioning input. v2 keeps the additive gradient path.
            initial = self.empty_pose_tokens.expand(camera_tokens.shape[0], -1, -1)
            condition = self.embed_pose(initial if previous is None else previous.detach())
            shift, scale, gate = self.poseLN_modulation(condition).chunk(3, dim=-1)
            features = gate * (self.adaln_norm(camera_tokens) * (1 + scale) + shift)
            mixed = self.trunk(features + camera_tokens)
            delta = self.pose_branch(self.trunk_norm(mixed[:, -1:]))  # [B,1,8]
            raw = delta if previous is None else previous + delta
            if self.gsd_embedding is None:
                stages.append(GeoTransform.from_raw(raw[:, 0]))
                previous = raw.detach()
            else:
                # Add the prior only for activation, never to the accumulated residual.
                values = raw[:, 0].float()
                stages.append(GeoTransform(
                    F.normalize(prior + values[:, :3], dim=-1, eps=1e-6),
                    F.normalize(values[:, 3:5], dim=-1, eps=1e-6),
                    values[:, 5:6], values[:, 6:8],
                ))
                previous = raw
        return tuple(stages)
