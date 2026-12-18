"""Framewise and joint attention for ground images followed by a satellite."""

# Based on the VGGT aggregator. See _vggt/LICENSE.txt.

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ._vggt.layers.block import Block
from ._vggt.layers.rope import RotaryPositionEmbedding2D
from ._vggt.layers.vision_transformer import vit_large


class JointAggregator(nn.Module):
    """Preserve VGGT attention keys and the original three view-token roles."""

    def __init__(
        self,
        image_size: int,
        *,
        patch_embed: nn.Module | None = None,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
    ) -> None:
        super().__init__()
        self.patch_size = 14
        num_register_tokens = 4
        self.patch_start_idx = 1 + num_register_tokens
        if patch_embed is None:
            patch_embed = vit_large(
                img_size=image_size,
                patch_size=self.patch_size,
                num_register_tokens=num_register_tokens,
                interpolate_antialias=True,
                interpolate_offset=0.0,
                block_chunks=0,
                init_values=1.0,
                drop_path_uniform=True,  # Zero drop path in every DINOv2 block.
            )
            patch_embed.mask_token.requires_grad_(False)
        self.patch_embed = patch_embed
        self.rope = RotaryPositionEmbedding2D(frequency=100)

        def attention_blocks() -> nn.ModuleList:
            return nn.ModuleList(
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=4.0,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    init_values=0.01,
                    qk_norm=True,
                    rope=self.rope,
                )
                for _ in range(depth)
            )

        self.frame_blocks = attention_blocks()
        self.global_blocks = attention_blocks()
        self.camera_token = nn.Parameter(torch.empty(1, 2, 1, embed_dim))
        self.register_token = nn.Parameter(torch.empty(1, 2, num_register_tokens, embed_dim))
        self.sat_camera_token = nn.Parameter(torch.empty(1, 1, 1, embed_dim))
        self.sat_register_token = nn.Parameter(torch.empty(1, 1, num_register_tokens, embed_dim))
        for token in (self.camera_token, self.register_token, self.sat_camera_token, self.sat_register_token):
            nn.init.normal_(token, std=1e-6)

        for name, values in (
            ("_resnet_mean", (0.485, 0.456, 0.406)),
            ("_resnet_std", (0.229, 0.224, 0.225)),
        ):
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32).view(1, 1, 3, 1, 1), persistent=False)

    def forward(self, images: Tensor) -> list[Tensor]:
        """Return layer features `[B,S,P,2C]` for the joint images `[B,S,3,H,W]`."""
        batch, views, channels, height, width = images.shape
        normalized = (images - self._resnet_mean) / self._resnet_std
        patches = self.patch_embed(normalized.reshape(batch * views, channels, height, width))
        if isinstance(patches, dict):
            patches = patches["x_norm_patchtokens"]
        camera = _expand_roles(self.camera_token, self.sat_camera_token, batch, views)
        register = _expand_roles(self.register_token, self.sat_register_token, batch, views)
        tokens = torch.cat((camera, register, patches), dim=1)  # [B*S,P,C]
        _, length, channels = tokens.shape

        patch_rows = torch.arange(height // self.patch_size, device=images.device)
        patch_columns = torch.arange(width // self.patch_size, device=images.device)
        # Position (0, 0) is reserved for the camera and register tokens.
        patch_positions = torch.cartesian_prod(patch_rows, patch_columns) + 1
        positions = torch.cat((patch_rows.new_zeros(self.patch_start_idx, 2), patch_positions))
        frame_positions = positions.expand(batch * views, -1, -1)
        global_positions = frame_positions.reshape(batch, views * length, 2)

        def run_block(block: Callable[..., Tensor], features: Tensor, pos: Tensor) -> Tensor:
            if self.training:
                return checkpoint(block, features, pos, use_reentrant=False)
            return block(features, pos=pos)

        layers = []
        for frame_block, global_block in zip(self.frame_blocks, self.global_blocks, strict=True):
            frame_features = run_block(frame_block, tokens, frame_positions)
            global_features = run_block(
                global_block, frame_features.reshape(batch, views * length, channels), global_positions
            )
            tokens = global_features.reshape(batch * views, length, channels)
            features = torch.cat((frame_features, tokens), dim=-1)
            layers.append(features.reshape(batch, views, length, 2 * channels))
        return layers


def _expand_roles(ground: Tensor, satellite: Tensor, batch: int, views: int) -> Tensor:
    """Return `[B*S,R,C]` with reference, other-ground, and satellite roles."""
    token_shape = ground.shape[2:]
    roles = torch.cat(
        (
            ground[:, :1].expand(batch, 1, *token_shape),
            ground[:, 1:].expand(batch, views - 2, *token_shape),
            satellite.expand(batch, 1, *token_shape),
        ),
        dim=1,
    )
    return roles.reshape(batch * views, *token_shape)
