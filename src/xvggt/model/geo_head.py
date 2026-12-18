"""Four-stage direct regression from the satellite camera token."""

# Based on the CrossView3D GeoHead. See _vggt/LICENSE.txt.

import torch
from torch import Tensor, nn

from ._vggt.layers.block import Block
from ._vggt.layers.mlp import Mlp
from .projection import GeoTransform


class GeoHead(nn.Module):
    """Refine one local-to-UV transform using ground and satellite camera tokens."""

    def __init__(self, dim_in: int) -> None:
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

    def forward(self, joint_tokens: Tensor) -> tuple[GeoTransform, ...]:
        """Read token zero from each view in `[B,S,P,2C]` and refine the map."""
        camera_tokens = self.token_norm(joint_tokens[:, :, 0])  # [B,S,2C]
        previous = None
        stages = []
        for _ in range(4):
            # Detach both the refinement input and the residual carry from the prior stage.
            initial = self.empty_pose_tokens.expand(camera_tokens.shape[0], -1, -1)
            condition = self.embed_pose(initial if previous is None else previous)
            shift, scale, gate = self.poseLN_modulation(condition).chunk(3, dim=-1)
            features = gate * (self.adaln_norm(camera_tokens) * (1 + scale) + shift)
            mixed = self.trunk(features + camera_tokens)
            delta = self.pose_branch(self.trunk_norm(mixed[:, -1:]))  # [B,1,8]
            raw = delta if previous is None else previous + delta
            stages.append(GeoTransform.from_raw(raw[:, 0]))
            previous = raw.detach()
        return tuple(stages)
