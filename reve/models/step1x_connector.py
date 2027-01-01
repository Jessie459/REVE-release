"""Connector between the Qwen2.5-VL instruction embeddings and the DiT of Step1X-Edit v1.1.

Adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio), Apache-2.0.
"""

import torch
from torch import nn

from .layers import attention, split_heads, timestep_embedding


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.unsqueeze(-1)
    return (x * mask).sum(dim=1) / mask.sum(dim=1)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(nn.functional.silu(self.fc1(x)))


class TextProjection(nn.Module):
    def __init__(self, in_dim: int, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_dim, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def forward(self, x):
        return self.linear_2(nn.functional.silu(self.linear_1(x)))


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        return self.mlp(timestep_embedding(t).to(t.dtype))


class TokenRefinerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.self_attn_qkv = nn.Linear(dim, 3 * dim)
        self.self_attn_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, 4 * dim)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))

    def forward(self, x, conditioning, attn_mask):
        gate_msa, gate_mlp = self.adaLN_modulation(conditioning).unsqueeze(1).chunk(2, dim=2)
        qkv = self.self_attn_qkv(self.norm1(x))
        query, key, value = split_heads(qkv, self.head_dim).chunk(3, dim=1)
        x = x + self.self_attn_proj(attention(query, key, value, attn_mask)) * gate_msa
        return x + self.mlp(self.norm2(x)) * gate_mlp


class TokenRefiner(nn.Module):
    def __init__(self, in_dim: int, dim: int, num_heads: int, depth: int):
        super().__init__()
        self.input_embedder = nn.Linear(in_dim, dim)
        self.t_embedder = TimestepEmbedder(dim)
        self.c_embedder = TextProjection(in_dim, dim)
        blocks = nn.ModuleList(TokenRefinerBlock(dim, num_heads) for _ in range(depth))
        self.individual_token_refiner = nn.ModuleDict({"blocks": blocks})

    def forward(self, x, t, mask):
        conditioning = self.t_embedder(t) + self.c_embedder(masked_mean(x, mask))
        valid = mask.bool()
        attn_mask = valid[:, None, None, :] & valid[:, None, :, None]
        attn_mask[..., 0] = True  # avoid all-masked rows for padding tokens
        x = self.input_embedder(x)
        for block in self.individual_token_refiner["blocks"]:
            x = block(x, conditioning, attn_mask)
        return x


class Step1XConnector(nn.Module):
    def __init__(self, in_dim: int = 3584, dim: int = 4096, num_heads: int = 32, depth: int = 2):
        super().__init__()
        self.S = TokenRefiner(in_dim, dim, num_heads, depth)
        self.global_proj_out = nn.Linear(in_dim, 768)

    def forward(self, prompt_emb, t, mask):
        """Return the token-level and the pooled instruction embeddings."""
        return self.S(prompt_emb, t, mask), self.global_proj_out(masked_mean(prompt_emb, mask))
