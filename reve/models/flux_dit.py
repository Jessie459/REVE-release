"""FLUX-style diffusion transformer used by Step1X-Edit and LongCat-Image-Edit.

Adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio), Apache-2.0.

Token order: [instruction, noisy image x(t), reference image x_ref].
"""

import torch
import torch.nn.functional as F
from torch import nn

from ..spatial_acceleration import KVCache
from .layers import RMSNorm, attention, split_heads, timestep_embedding


def rotary_embedding(ids: torch.Tensor, axes_dim=(16, 56, 56), theta: float = 10000.0) -> torch.Tensor:
    """Rotation matrices for [B, L, 3] position ids, [B, 1, L, D / 2, 2, 2]."""
    rotations = []
    for axis, dim in enumerate(axes_dim):
        frequencies = 1.0 / theta ** (torch.arange(0, dim, 2, dtype=torch.float64, device=ids.device) / dim)
        angles = ids[..., axis, None] * frequencies
        cos, sin = angles.cos(), angles.sin()
        rotations.append(torch.stack([cos, -sin, sin, cos], dim=-1).unflatten(-1, (2, 2)).float())
    return torch.cat(rotations, dim=-3).unsqueeze(1)


def apply_rotary(x: torch.Tensor, rotary: torch.Tensor) -> torch.Tensor:
    pairs = x.float().unflatten(-1, (-1, 1, 2))
    rotated = rotary[..., 0] * pairs[..., 0] + rotary[..., 1] * pairs[..., 1]
    return rotated.flatten(-2).type_as(x)


class RegionAttention:
    """Attention state shared by all blocks during one DiT evaluation.

    In a full-image evaluation, queries, keys, and values cover the same tokens. In an edit-region
    evaluation, queries cover [instruction, edit tokens] only, and keys and values are completed to
    the full sequence from the KV cache.
    """

    def __init__(self, rotary, text_length: int, edit_index: torch.Tensor | None, kv_cache: KVCache | None):
        self.text_length = text_length
        self.edit_index = edit_index
        self.kv_cache = kv_cache
        self.key_rotary = rotary
        if edit_index is None:
            self.query_rotary = rotary
        else:
            text = torch.arange(text_length, device=edit_index.device)
            self.query_rotary = rotary[:, :, torch.cat([text, text_length + edit_index])]

    def __call__(self, block_id: int, query, key, value):
        if self.edit_index is not None:
            key, value = self.kv_cache.complete(block_id, key, value, self.text_length, self.edit_index)
        elif self.kv_cache is not None:
            self.kv_cache.store(block_id, key, value, self.text_length)
        return attention(apply_rotary(query, self.query_rotary), apply_rotary(key, self.key_rotary), value)


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.timestep_embedder = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, timestep, dtype):
        return self.timestep_embedder(timestep_embedding(timestep).to(dtype))


class AdaLayerNorm(nn.Module):
    """Layer normalization with `num_outputs` modulation vectors: shift, scale, then the remaining ones."""

    def __init__(self, dim: int, num_outputs: int):
        super().__init__()
        self.num_outputs = num_outputs
        self.linear = nn.Linear(dim, num_outputs * dim)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x, conditioning):
        modulation = self.linear(F.silu(conditioning)).unsqueeze(1)
        shift, scale, *others = modulation.chunk(self.num_outputs, dim=2)
        return self.norm(x) * (1 + scale) + shift, *others


def feed_forward(dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"), nn.Linear(4 * dim, dim))


class JointAttention(nn.Module):
    """Attention over image (a) and instruction (b) tokens with separate projections."""

    def __init__(self, dim: int, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        for stream in ("a", "b"):
            setattr(self, f"{stream}_to_qkv", nn.Linear(dim, 3 * dim))
            setattr(self, f"{stream}_to_out", nn.Linear(dim, dim))
            setattr(self, f"norm_q_{stream}", RMSNorm(head_dim))
            setattr(self, f"norm_k_{stream}", RMSNorm(head_dim))

    def forward(self, image, text, block_id: int, region_attention: RegionAttention):
        q_a, k_a, v_a = split_heads(self.a_to_qkv(image), self.head_dim).chunk(3, dim=1)
        q_b, k_b, v_b = split_heads(self.b_to_qkv(text), self.head_dim).chunk(3, dim=1)
        query = torch.cat([self.norm_q_b(q_b), self.norm_q_a(q_a)], dim=2)
        key = torch.cat([self.norm_k_b(k_b), self.norm_k_a(k_a)], dim=2)
        value = torch.cat([v_b, v_a], dim=2)

        x = region_attention(block_id, query, key, value)
        text_length = text.shape[1]
        return self.a_to_out(x[:, text_length:]), self.b_to_out(x[:, :text_length])


class JointTransformerBlock(nn.Module):
    def __init__(self, dim: int, head_dim: int):
        super().__init__()
        self.attn = JointAttention(dim, head_dim)
        self.norm1_a = AdaLayerNorm(dim, 6)
        self.norm1_b = AdaLayerNorm(dim, 6)
        self.norm2_a = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2_b = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff_a = feed_forward(dim)
        self.ff_b = feed_forward(dim)

    def forward(self, image, text, conditioning, block_id: int, region_attention: RegionAttention):
        image_norm, gate_msa_a, shift_a, scale_a, gate_mlp_a = self.norm1_a(image, conditioning)
        text_norm, gate_msa_b, shift_b, scale_b, gate_mlp_b = self.norm1_b(text, conditioning)
        image_attn, text_attn = self.attn(image_norm, text_norm, block_id, region_attention)

        image = image + gate_msa_a * image_attn
        image = image + gate_mlp_a * self.ff_a(self.norm2_a(image) * (1 + scale_a) + shift_a)
        text = text + gate_msa_b * text_attn
        text = text + gate_mlp_b * self.ff_b(self.norm2_b(text) * (1 + scale_b) + shift_b)
        return image, text


class SingleTransformerBlock(nn.Module):
    """Parallel attention and feed-forward over the concatenated [instruction, image] tokens."""

    def __init__(self, dim: int, head_dim: int):
        super().__init__()
        self.dim = dim
        self.head_dim = head_dim
        self.norm = AdaLayerNorm(dim, 3)
        self.to_qkv_mlp = nn.Linear(dim, 7 * dim)
        self.norm_q_a = RMSNorm(head_dim)
        self.norm_k_a = RMSNorm(head_dim)
        self.proj_out = nn.Linear(5 * dim, dim)

    def forward(self, tokens, conditioning, block_id: int, region_attention: RegionAttention):
        x, gate = self.norm(tokens, conditioning)
        qkv, mlp = self.to_qkv_mlp(x).split([3 * self.dim, 4 * self.dim], dim=2)
        query, key, value = split_heads(qkv, self.head_dim).chunk(3, dim=1)
        x = region_attention(block_id, self.norm_q_a(query), self.norm_k_a(key), value)
        return tokens + gate * self.proj_out(torch.cat([x, F.gelu(mlp, approximate="tanh")], dim=2))


class FluxDiT(nn.Module):
    def __init__(
        self,
        num_blocks: int = 19,
        num_single_blocks: int = 38,
        context_dim: int = 4096,
        pooled_context_dim: int | None = 768,
        in_channels: int = 64,
        dim: int = 3072,
        head_dim: int = 128,
    ):
        super().__init__()
        self.time_embedder = TimestepEmbedder(dim)
        self.pooled_text_embedder = None
        if pooled_context_dim is not None:
            self.pooled_text_embedder = nn.Sequential(
                nn.Linear(pooled_context_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
            )
        self.context_embedder = nn.Linear(context_dim, dim)
        self.x_embedder = nn.Linear(in_channels, dim)
        self.blocks = nn.ModuleList(JointTransformerBlock(dim, head_dim) for _ in range(num_blocks))
        self.single_blocks = nn.ModuleList(SingleTransformerBlock(dim, head_dim) for _ in range(num_single_blocks))
        self.final_norm_out = AdaLayerNorm(dim, 2)
        self.final_proj_out = nn.Linear(dim, in_channels)

    def forward(
        self,
        latents: torch.Tensor,
        reference: torch.Tensor,
        timestep: torch.Tensor,
        prompt_emb: torch.Tensor,
        position_ids: torch.Tensor,
        pooled_prompt_emb: torch.Tensor | None = None,
        edit_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Predict the velocities of all image tokens, or of the edit tokens only if `edit_mask` is given.

        `position_ids` covers the full sequence: [instruction, noisy image, reference image].
        """
        num_tokens = latents.shape[1]
        text_length = prompt_emb.shape[1]
        edit_index = None if edit_mask is None else edit_mask.nonzero().flatten()

        conditioning = self.time_embedder(timestep, latents.dtype)
        if self.pooled_text_embedder is not None:
            conditioning = conditioning + self.pooled_text_embedder(pooled_prompt_emb)
        text = self.context_embedder(prompt_emb)
        image = self.x_embedder(torch.cat([latents, reference], dim=1))
        if edit_index is not None:
            image = image[:, edit_index]
        region_attention = RegionAttention(rotary_embedding(position_ids), text_length, edit_index, kv_cache)

        for block_id, block in enumerate(self.blocks):
            image, text = block(image, text, conditioning, block_id, region_attention)
        tokens = torch.cat([text, image], dim=1)
        for block_id, block in enumerate(self.single_blocks, start=len(self.blocks)):
            tokens = block(tokens, conditioning, block_id, region_attention)

        (tokens,) = self.final_norm_out(tokens[:, text_length:], conditioning)
        return self.final_proj_out(tokens)[:, :num_tokens]
