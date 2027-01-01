"""Building blocks shared by the diffusion transformers."""

import math

import torch
import torch.nn.functional as F
from torch import nn


def timestep_embedding(t: torch.Tensor, dim: int = 256, scale: float = 1.0) -> torch.Tensor:
    """Sinusoidal embedding of timesteps, [B] -> [B, dim]."""
    half = dim // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    angles = scale * (t[:, None].float() * frequencies[None])
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def split_heads(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    """[B, L, H * D] -> [B, H, L, D]"""
    return x.view(x.shape[0], x.shape[1], -1, head_dim).transpose(1, 2)


def attention(query, key, value, attn_mask=None) -> torch.Tensor:
    """Scaled dot-product attention that also merges the heads, [B, H, L, D] -> [B, L, H * D]."""
    x = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask)
    return x.transpose(1, 2).flatten(2).to(query.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        variance = x.float().square().mean(-1, keepdim=True)
        return (x * torch.rsqrt(variance + self.eps)).to(x.dtype) * self.weight
