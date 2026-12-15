"""SiT-I: text-conditional latent transformer (DiT/SiT backbone with joint image-text attention)."""

from pathlib import Path

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

from t2i_imagenet.models.layers import (
    FlattenDiTBlock,
    PatchEmbedding,
    RewardConditioning,
    RMSNorm,
    TextEmbedding,
    TextRefineBlock,
    TimestepEmbedder,
)

# Flan-T5-XL embedding of the empty prompt (null condition for classifier-free guidance).
DEFAULT_NULL_TOKEN_PATH = str(Path(__file__).resolve().parents[1] / "assets" / "flan_t5_xl_uncond.npy")


class DiTTextCond(nn.Module):
    """Latent text-to-image transformer.

    - patch embedding + learnable position embedding for the image latent;
    - Flan-T5-XL text embeddings -> projection -> RMSNorm -> registers + position embedding
      -> ``num_text_refine_blocks`` time-conditioned self-attention blocks;
    - optional MIRO reward tokens prepended to the text sequence;
    - ``num_blocks`` blocks where image queries attend to [image ; text] keys (AdaLN from time);
    - AdaLN final layer predicting the flow-matching velocity.
    """

    def __init__(
        self,
        num_blocks: int = 24,
        embed_dim: int = 1024,
        num_heads: int = 16,
        patch_size: int = 2,
        in_channels: int = 4,
        resolution: int = 32,
        ffn_expansion_factor: int = 4,
        num_text_refine_blocks: int = 4,
        null_token_path: str = DEFAULT_NULL_TOKEN_PATH,
        num_text_tokens_per_sample: int = 256,
        num_text_registers: int = 16,
        text_embedding_dim: int = 2048,
        unconditional_drop_prob: float = 0.1,
        reward_keys: list = None,
        reward_dropout: float = 0.8,
        reward_scaling_factor: float = 1000.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.resolution = resolution
        self.text_embedding_dim = text_embedding_dim
        num_patches = (resolution // patch_size) ** 2
        patch_dim = in_channels * patch_size**2

        self.patch_embedding = nn.Sequential(PatchEmbedding(patch_size), nn.Linear(patch_dim, embed_dim))
        self.position_embedding = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)
        self.time_embedder = TimestepEmbedder(embed_dim)

        self.text_embedder = TextEmbedding(
            null_token_path=null_token_path,
            num_text_tokens_per_sample=num_text_tokens_per_sample,
            embedding_dim=embed_dim,
            unconditional_drop_prob=unconditional_drop_prob,
            num_text_registers=num_text_registers,
            text_embedding_dim=text_embedding_dim,
        )
        self.text_proj_norm = RMSNorm(embed_dim)
        self.text_pos_embedding = nn.Parameter(
            torch.randn(1, num_text_registers + num_text_tokens_per_sample, embed_dim) * 0.02
        )
        self.text_refine_blocks = nn.ModuleList(
            [TextRefineBlock(embed_dim, num_heads, ffn_expansion_factor) for _ in range(num_text_refine_blocks)]
        )
        self.blocks = nn.ModuleList(
            [FlattenDiTBlock(embed_dim, num_heads, ffn_expansion_factor) for _ in range(num_blocks)]
        )

        self.final_norm = RMSNorm(embed_dim)
        self.final_adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 2 * embed_dim))
        self.output_proj = nn.Linear(embed_dim, patch_dim)
        self.unpatchify = Rearrange(
            "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
            h=resolution // patch_size,
            w=resolution // patch_size,
            p1=patch_size,
            p2=patch_size,
            c=in_channels,
        )

        self.reward_keys = list(reward_keys) if reward_keys else None
        self.reward_embedder = (
            RewardConditioning(self.reward_keys, embed_dim, reward_dropout, reward_scaling_factor)
            if self.reward_keys
            else None
        )
        self._init_weights()

    def _init_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)
        nn.init.normal_(self.time_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embedder.mlp[2].weight, std=0.02)
        for block in [*self.text_refine_blocks, *self.blocks]:
            nn.init.constant_(block.adaLN_modulation[1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[1].bias, 0)
        for layer in (self.final_adaLN_modulation[1], self.output_proj):
            nn.init.constant_(layer.weight, 0)
            nn.init.constant_(layer.bias, 0)

    @property
    def null_condition(self):
        """Flan-T5-XL embedding of the empty prompt, shape (num_text_tokens, text_embedding_dim)."""
        return self.text_embedder.null_embedding

    def forward(self, batch):
        """``batch``: dict with ``noisy_imgs`` (B, C, H, W), ``timesteps`` (B,) in [0, 1] (0 = noise),
        ``conditions`` (B, L, text_dim), ``masks`` (B, L) and optionally ``{key}_reward`` (B,).
        Writes the predicted velocity to ``batch["out"]``."""
        x = self.patch_embedding(batch["noisy_imgs"]) + self.position_embedding
        t_emb = self.time_embedder(batch["timesteps"])  # (B, 1, D)
        temb = t_emb.squeeze(1)

        text_emb, mask, drop_indices = self.text_embedder(batch["conditions"], batch["masks"])
        text_emb = self.text_proj_norm(text_emb) + self.text_pos_embedding
        if self.reward_embedder is not None:
            reward_tokens, reward_mask = self.reward_embedder(batch, joint_drop_mask=drop_indices)
            text_emb = torch.cat([reward_tokens, text_emb], dim=1)
            mask = torch.cat([reward_mask, mask], dim=1)

        for block in self.text_refine_blocks:
            text_emb = block(text_emb, t_emb, mask=mask)
        for block in self.blocks:
            x = block(x, text_emb, temb, mask=mask)

        shift, scale = self.final_adaLN_modulation(temb).chunk(2, dim=-1)
        x = self.final_norm(x) * (1 + scale[:, None]) + shift[:, None]
        batch["out"] = self.unpatchify(self.output_proj(x))
        return batch
