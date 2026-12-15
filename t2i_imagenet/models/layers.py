"""Building blocks of the SiT-I text-to-image transformer."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange


class RMSNorm(nn.Module):
    """Root mean square layer norm (computed in float32)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        x_dtype = x.dtype
        x = x.float()
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        return (x / rms * self.weight).to(x_dtype)


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward with a fused gate/value projection (JiT style)."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim)
        self.w3 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class FeedForwardBlock(nn.Module):
    def __init__(self, embed_dim: int, expansion_factor: int = 4):
        super().__init__()
        self.pff = SwiGLUFFN(embed_dim, embed_dim * expansion_factor)

    def forward(self, x):
        return self.pff(x)


class AttentionBlock(nn.Module):
    """Multi-head self-attention with RMS QK-normalization and a key padding mask."""

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.kv_proj = nn.Linear(embed_dim, 2 * embed_dim)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, mask=None):
        q = self.q_proj(x)
        k, v = self.kv_proj(x).chunk(2, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.num_heads) for t in (q, k, v))
        q, k = self.q_norm(q), self.k_norm(k)
        if mask is not None:
            mask = rearrange(mask, "b t -> b 1 1 t")
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out_proj(rearrange(out, "b h n d -> b n (h d)"))


class TextRefineBlock(nn.Module):
    """AdaLN-Zero transformer block, used to refine text tokens conditioned on time."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_expansion_factor: int = 4):
        super().__init__()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 6 * embed_dim))
        self.sa_ln = RMSNorm(embed_dim)
        self.img_self_attn = AttentionBlock(embed_dim, num_heads)
        self.ffn_ln = RMSNorm(embed_dim)
        self.ffn = FeedForwardBlock(embed_dim, ffn_expansion_factor)

    def forward(self, x, c, mask=None):
        c = reduce(c, "b n d -> b d", "sum")
        shift_sa, scale_sa, gate_sa, shift_ffn, scale_ffn, gate_ffn = self.adaLN_modulation(c).chunk(6, dim=-1)
        h = self.sa_ln(x) * (1 + scale_sa.unsqueeze(1)) + shift_sa.unsqueeze(1)
        x = x + gate_sa.unsqueeze(1) * self.img_self_attn(h, mask=mask)
        h = self.ffn_ln(x) * (1 + scale_ffn.unsqueeze(1)) + shift_ffn.unsqueeze(1)
        return x + gate_ffn.unsqueeze(1) * self.ffn(h)


class FlattenAttention(nn.Module):
    """Image queries attend to the concatenation of image and text keys/values."""

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv_x = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.kv_y = nn.Linear(embed_dim, embed_dim * 2, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x, y, mask=None):
        B, N_img, C = x.shape
        N_txt = y.shape[1]
        q, kx, vx = self.qkv_x(x).reshape(B, N_img, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        ky, vy = self.kv_y(y).reshape(B, N_txt, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, kx, ky = self.q_norm(q), self.k_norm(kx), self.k_norm(ky)
        k = torch.cat([kx, ky], dim=2)
        v = torch.cat([vx, vy], dim=2)
        attn_mask = None
        if mask is not None:
            joint = torch.cat([torch.ones(B, N_img, dtype=torch.bool, device=x.device), mask.bool()], dim=-1)
            attn_mask = joint[:, None, None, :].expand(-1, self.num_heads, N_img, -1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(out.transpose(1, 2).reshape(B, N_img, C))


class FlattenDiTBlock(nn.Module):
    """AdaLN (time) + joint image/text attention + SwiGLU FFN. Text tokens are not updated."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_expansion_factor: int = 4):
        super().__init__()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 6 * embed_dim))
        self.sa_ln = RMSNorm(embed_dim)
        self.ffn_ln = RMSNorm(embed_dim)
        self.attn = FlattenAttention(embed_dim, num_heads)
        self.ffn = FeedForwardBlock(embed_dim, ffn_expansion_factor)

    def forward(self, x, text, temb, mask=None):
        shift_sa, scale_sa, gate_sa, shift_ffn, scale_ffn, gate_ffn = self.adaLN_modulation(temb).chunk(6, dim=-1)
        h = (1 + scale_sa[:, None]) * self.sa_ln(x) + shift_sa[:, None]
        x = x + gate_sa[:, None] * self.attn(h, text, mask=mask)
        h = (1 + scale_ffn[:, None]) * self.ffn_ln(x) + shift_ffn[:, None]
        return x + gate_ffn[:, None] * self.ffn(h)


class PatchEmbedding(nn.Module):
    """(b, c, h, w) -> (b, (h/p)*(w/p), c*p*p)."""

    def __init__(self, patch_size: int):
        super().__init__()
        self.patch_embedding = nn.Sequential(
            nn.Unfold(kernel_size=patch_size, stride=patch_size), Rearrange("b d t -> b t d")
        )

    def forward(self, x):
        return self.patch_embedding(x)


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep features followed by an MLP."""

    def __init__(self, embed_dim: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size)).unsqueeze(1)


class ConcatRegisterTokens(nn.Module):
    def __init__(self, num_tokens: int, embedding_dim: int):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(1, num_tokens, embedding_dim))
        nn.init.trunc_normal_(self.tokens, std=0.02, a=-0.04, b=0.04)

    def forward(self, x):
        return torch.cat((repeat(self.tokens, "1 t d -> b t d", b=x.shape[0]), x), dim=1)


class TextRegister(nn.Module):
    """Prepends learnable register tokens to the text sequence (and True to its mask)."""

    def __init__(self, num_text_registers: int, embedding_dim: int):
        super().__init__()
        self.num_text_registers = num_text_registers
        self.text_register_concater = ConcatRegisterTokens(num_text_registers, embedding_dim)

    def forward(self, text, mask):
        ones = torch.ones(mask.shape[0], self.num_text_registers, dtype=mask.dtype, device=mask.device)
        return self.text_register_concater(text), torch.cat((ones, mask), dim=1)


class TextEmbedding(nn.Module):
    """CFG label dropping (replace with the T5 empty-prompt embedding) + projection + registers."""

    def __init__(
        self,
        null_token_path: str,
        num_text_tokens_per_sample: int = 256,
        embedding_dim: int = 1024,
        unconditional_drop_prob: float = 0.1,
        num_text_registers: int = 16,
        text_embedding_dim: int = 2048,
    ):
        super().__init__()
        if null_token_path is not None:
            null = torch.as_tensor(np.load(null_token_path), dtype=torch.float)
        else:  # filled in when loading a checkpoint
            null = torch.zeros(1, text_embedding_dim)
        self.register_buffer("null_embedding", repeat(null, "1 d -> t d", t=num_text_tokens_per_sample).clone())
        self.unconditional_drop_prob = unconditional_drop_prob
        self.projection = nn.Linear(text_embedding_dim, embedding_dim)
        self.text_register_block = TextRegister(num_text_registers, embedding_dim)

    def forward(self, text, mask):
        drop_indices = None
        if self.training and self.unconditional_drop_prob > 0.0:
            drop_indices = torch.rand(text.shape[0], device=text.device) < self.unconditional_drop_prob
            text = torch.where(drop_indices[:, None, None], self.null_embedding, text)
            mask = torch.where(drop_indices[:, None], True, mask)
        text, mask = self.text_register_block(self.projection(text), mask)
        return text, mask, drop_indices


class FourierEncoding(nn.Module):
    """Random Fourier features (EDM2)."""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.register_buffer("freqs", 2 * np.pi * torch.randn(embedding_dim))
        self.register_buffer("phases", 2 * np.pi * torch.rand(embedding_dim))

    def _apply(self, fn, recurse=True):
        # Keep the frequencies in fp32 when the model is cast to half precision: they multiply
        # inputs of up to 1000, so rounding them would scramble the encoding.
        freqs, phases = self.freqs, self.phases
        super()._apply(fn, recurse)
        if self.freqs.dtype != freqs.dtype:
            self.freqs, self.phases = freqs.to(self.freqs.device), phases.to(self.phases.device)
        return self

    def forward(self, x):
        return (torch.outer(x, self.freqs) + self.phases).cos() * np.sqrt(2)


class ContinuousValEmbedding(nn.Module):
    """Embeds a scalar in [0, 1] into a single token: Fourier features -> z-norm -> MLP."""

    def __init__(self, embedding_dim: int, embedding_dim_expansion_factor: int = 4, scaling_factor: float = 1000):
        super().__init__()
        self.embedder = FourierEncoding(embedding_dim)
        out_features = int(embedding_dim * embedding_dim_expansion_factor)
        self.projector = nn.Sequential(
            nn.Linear(embedding_dim, out_features),
            nn.SiLU(),
            nn.Linear(out_features, out_features),
            Rearrange("b c -> b 1 c"),
        )
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.embedder(x * self.scaling_factor)
        x = (x - x.mean(dim=-1, keepdim=True)) / x.std(dim=-1, keepdim=True)
        return self.projector(x)


class RewardConditioning(nn.Module):
    """MIRO multi-reward conditioning: one token per reward score.

    Expects ``batch[f"{key}_reward"]`` of shape (B,) (quantile ranks in [0, 1], NaN = unconditional).
    During training each reward is dropped independently with prob ``reward_dropout`` (at least one
    is kept), and all rewards are dropped together with the text for CFG.
    """

    def __init__(self, reward_keys, embedding_dim: int, reward_dropout: float = 0.8, scaling_factor: float = 1000.0):
        super().__init__()
        self.reward_keys = list(reward_keys)
        self.num_rewards = len(self.reward_keys)
        self.reward_dropout = reward_dropout
        self.reward_embedders = nn.ModuleDict(
            {
                key: ContinuousValEmbedding(embedding_dim // 4, 4, scaling_factor)
                for key in self.reward_keys
            }
        )
        self.reward_positional_embedding = nn.Parameter(torch.randn(self.num_rewards, embedding_dim))
        nn.init.trunc_normal_(self.reward_positional_embedding, std=0.02, a=-0.04, b=0.04)

    def _create_dropout_mask(self, batch_size, device):
        if self.reward_dropout <= 0.0:
            return torch.ones(batch_size, self.num_rewards, device=device)
        mask = torch.bernoulli(torch.ones(batch_size, self.num_rewards, device=device) * (1 - self.reward_dropout))
        zero_rows = (mask.sum(dim=1) == 0).unsqueeze(1)
        random_indices = torch.randint(0, self.num_rewards, (batch_size,), device=device)
        fallback = torch.zeros_like(mask)
        fallback.scatter_(1, random_indices.unsqueeze(1), 1.0)
        return torch.where(zero_rows, fallback, mask)

    def forward(self, batch, joint_drop_mask=None):
        batch_size, device = batch["conditions"].shape[0], batch["conditions"].device
        nan = torch.full((batch_size,), float("nan"), device=device)
        raw = torch.stack([batch.get(f"{k}_reward", nan).float() for k in self.reward_keys], dim=1)
        clean = torch.nan_to_num(raw, nan=0.0)
        tokens = torch.stack(
            [self.reward_embedders[k](clean[:, i]).squeeze(1) for i, k in enumerate(self.reward_keys)], dim=1
        )
        if self.training:
            content_mask = self._create_dropout_mask(batch_size, device)
            if joint_drop_mask is not None:
                content_mask = content_mask * (~joint_drop_mask).to(content_mask.dtype).unsqueeze(1)
        else:
            content_mask = (~torch.isnan(raw)).to(tokens.dtype)
        tokens = tokens * content_mask.unsqueeze(-1) + self.reward_positional_embedding.unsqueeze(0)
        return tokens, torch.ones(batch_size, self.num_rewards, dtype=torch.bool, device=device)
