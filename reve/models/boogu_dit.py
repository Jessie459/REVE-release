"""Diffusion transformer of Boogu-Image-0.1-Edit, for one reference image and batch size 1.

Adapted from the Boogu-Image integration in DiffSynth-Studio
(https://github.com/modelscope/DiffSynth-Studio), Apache-2.0.

Token order: [instruction, reference image x_ref, noisy image x(t)].
"""

import torch
import torch.nn.functional as F
from torch import nn

from ..spatial_acceleration import KVCache
from .layers import attention, split_heads, timestep_embedding


def rotary_embedding(ids: torch.Tensor, dim_per_axis: int = 40, theta: float = 10000.0) -> torch.Tensor:
    """Complex rotations for [L, 3] position ids, [1, 1, L, D / 2]."""
    exponent = torch.arange(0, dim_per_axis, 2, dtype=torch.float64, device=ids.device) / dim_per_axis
    angles = (ids[..., None] * (1.0 / theta**exponent)).flatten(1)
    return torch.polar(torch.ones_like(angles), angles)[None, None]


def apply_rotary(x: torch.Tensor, rotary: torch.Tensor) -> torch.Tensor:
    rotated = torch.view_as_complex(x.float().unflatten(-1, (-1, 2))) * rotary
    return torch.view_as_real(rotated).flatten(-2).type_as(x)


def grid_position_ids(first_axis: int, grid_size: tuple[int, int], device) -> torch.Tensor:
    height, width = grid_size
    rows, columns = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    return torch.stack([torch.full_like(rows, first_axis), rows, columns], dim=-1).flatten(0, 1).to(device)


class RegionAttention:
    """Attention state of one token stream during one DiT evaluation.

    In an edit-region evaluation, `rotary` covers [instruction, edit tokens] only, and keys and
    values are completed to the full sequence from the KV cache. Keys are cached after rotation.
    """

    def __init__(self, rotary, text_length: int = 0, edit_index=None, kv_cache: KVCache | None = None):
        self.text_length = text_length
        self.edit_index = edit_index
        self.kv_cache = kv_cache
        self.rotary = rotary
        if edit_index is not None:
            text = torch.arange(text_length, device=edit_index.device)
            self.rotary = rotary[:, :, torch.cat([text, text_length + edit_index])]

    def __call__(self, block_id, query, key, value):
        query, key = apply_rotary(query, self.rotary), apply_rotary(key, self.rotary)
        if self.edit_index is not None:
            key, value = self.kv_cache.complete(block_id, key, value, self.text_length, self.edit_index)
        elif self.kv_cache is not None:
            self.kv_cache.store(block_id, key, value, self.text_length)

        groups = query.shape[1] // key.shape[1]  # grouped-query attention
        key, value = key.repeat_interleave(groups, dim=1), value.repeat_interleave(groups, dim=1)
        attn_mask = torch.ones(1, 1, 1, key.shape[2], dtype=torch.bool, device=key.device)
        return attention(query, key, value, attn_mask)


class AdaRMSNorm(nn.Module):
    """RMS normalization scaled by the timestep embedding; also returns three modulation vectors."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.linear = nn.Linear(min(dim, 1024), 4 * dim)
        self.norm = nn.RMSNorm(dim, eps=eps)

    def forward(self, x, time_emb):
        scale, *others = self.linear(F.silu(time_emb)).unsqueeze(1).chunk(4, dim=2)
        return self.norm(x) * (1 + scale), *others


class AdaLayerNormOut(nn.Module):
    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(min(dim, 1024), dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.linear_2 = nn.Linear(dim, out_dim)

    def forward(self, x, time_emb):
        return self.linear_2(self.norm(x) * (1 + self.linear_1(F.silu(time_emb))[:, None]))


class FeedForward(nn.Module):
    def __init__(self, dim: int, multiple_of: int = 256):
        super().__init__()
        hidden_dim = multiple_of * ((4 * dim + multiple_of - 1) // multiple_of)
        self.linear_1 = nn.Linear(dim, hidden_dim, bias=False)
        self.linear_2 = nn.Linear(hidden_dim, dim, bias=False)
        self.linear_3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        gate = F.silu(self.linear_1(x).float()).to(x.dtype)
        return self.linear_2(gate * self.linear_3(x))


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        self.head_dim = dim // num_heads
        kv_dim = self.head_dim * num_kv_heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, kv_dim, bias=False)
        self.to_v = nn.Linear(dim, kv_dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False)])
        self.norm_q = nn.RMSNorm(self.head_dim, eps=1e-5)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=1e-5)

    def forward(self, x, block_id, region_attention: RegionAttention):
        query = self.norm_q(split_heads(self.to_q(x), self.head_dim))
        key = self.norm_k(split_heads(self.to_k(x), self.head_dim))
        value = split_heads(self.to_v(x), self.head_dim)
        return self.to_out[0](region_attention(block_id, query, key, value))


class JointAttention(nn.Module):
    """Attention over [instruction, image] with separate projections for the two streams."""

    def __init__(self, dim: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        self.head_dim = dim // num_heads
        kv_dim = self.head_dim * num_kv_heads
        for stream in ("img", "instruct"):
            setattr(self, f"{stream}_to_q", nn.Linear(dim, dim, bias=False))
            setattr(self, f"{stream}_to_k", nn.Linear(dim, kv_dim, bias=False))
            setattr(self, f"{stream}_to_v", nn.Linear(dim, kv_dim, bias=False))
            setattr(self, f"{stream}_out", nn.Linear(dim, dim, bias=False))
        self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False)])
        self.norm_q = nn.RMSNorm(self.head_dim, eps=1e-5)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=1e-5)

    def forward(self, image, text, block_id, region_attention: RegionAttention):
        query = torch.cat([self.instruct_to_q(text), self.img_to_q(image)], dim=1)
        key = torch.cat([self.instruct_to_k(text), self.img_to_k(image)], dim=1)
        value = torch.cat([self.instruct_to_v(text), self.img_to_v(image)], dim=1)
        query = self.norm_q(split_heads(query, self.head_dim))
        key = self.norm_k(split_heads(key, self.head_dim))
        value = split_heads(value, self.head_dim)

        x = region_attention(block_id, query, key, value)
        text_length = text.shape[1]
        x = torch.cat([self.instruct_out(x[:, :text_length]), self.img_out(x[:, text_length:])], dim=1)
        x = self.to_out[0](x)
        return x[:, text_length:], x[:, :text_length]


class TransformerBlock(nn.Module):
    """Single-stream block; the instruction refiner uses it without timestep modulation."""

    def __init__(self, dim: int, num_heads: int, num_kv_heads: int, eps: float, modulation: bool = True):
        super().__init__()
        self.modulation = modulation
        self.attn = Attention(dim, num_heads, num_kv_heads)
        self.feed_forward = FeedForward(dim)
        self.norm1 = AdaRMSNorm(dim, eps) if modulation else nn.RMSNorm(dim, eps=eps)
        self.norm2 = nn.RMSNorm(dim, eps=eps)
        self.ffn_norm1 = nn.RMSNorm(dim, eps=eps)
        self.ffn_norm2 = nn.RMSNorm(dim, eps=eps)

    def forward(self, x, region_attention: RegionAttention, time_emb=None, block_id=None):
        if not self.modulation:
            x = x + self.norm2(self.attn(self.norm1(x), block_id, region_attention))
            return x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))

        x_norm, gate_msa, scale_mlp, gate_mlp = self.norm1(x, time_emb)
        x = x + gate_msa.tanh() * self.norm2(self.attn(x_norm, block_id, region_attention))
        return x + gate_mlp.tanh() * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * (1 + scale_mlp)))


class DoubleStreamBlock(nn.Module):
    """Joint attention over [instruction, image], followed by self-attention over the image."""

    def __init__(self, dim: int, num_heads: int, num_kv_heads: int, eps: float):
        super().__init__()
        self.img_instruct_attn = JointAttention(dim, num_heads, num_kv_heads)
        self.img_self_attn = Attention(dim, num_heads, num_kv_heads)
        self.img_feed_forward = FeedForward(dim)
        self.img_norm1 = AdaRMSNorm(dim, eps)
        self.img_norm2 = AdaRMSNorm(dim, eps)
        self.img_norm3 = AdaRMSNorm(dim, eps)
        self.img_attn_norm = nn.RMSNorm(dim, eps=eps)
        self.img_self_attn_norm = nn.RMSNorm(dim, eps=eps)
        self.img_ffn_norm1 = nn.RMSNorm(dim, eps=eps)
        self.img_ffn_norm2 = nn.RMSNorm(dim, eps=eps)

        self.instruct_feed_forward = FeedForward(dim)
        self.instruct_norm1 = AdaRMSNorm(dim, eps)
        self.instruct_norm2 = AdaRMSNorm(dim, eps)
        self.instruct_attn_norm = nn.RMSNorm(dim, eps=eps)
        self.instruct_ffn_norm1 = nn.RMSNorm(dim, eps=eps)
        self.instruct_ffn_norm2 = nn.RMSNorm(dim, eps=eps)

    def forward(self, image, text, joint_attention, image_attention, time_emb, block_id: int):
        image_norm1, image_gate_msa, image_scale_mlp, image_gate_mlp = self.img_norm1(image, time_emb)
        image_norm2, image_shift_mlp, _, _ = self.img_norm2(image, time_emb)
        image_norm3, image_gate_self, _, _ = self.img_norm3(image, time_emb)
        text_norm1, text_gate_msa, text_scale_mlp, text_gate_mlp = self.instruct_norm1(text, time_emb)
        text_norm2, text_shift_mlp, _, _ = self.instruct_norm2(text, time_emb)

        image_attn, text_attn = self.img_instruct_attn(image_norm1, text_norm1, ("joint", block_id), joint_attention)
        image_self_attn = self.img_self_attn(image_norm3, ("image", block_id), image_attention)

        image = image + image_gate_msa.tanh() * self.img_attn_norm(image_attn)
        image = image + image_gate_self.tanh() * self.img_self_attn_norm(image_self_attn)
        image_mlp = self.img_ffn_norm1((1 + image_scale_mlp) * image_norm2 + image_shift_mlp)
        image = image + image_gate_mlp.tanh() * self.img_ffn_norm2(self.img_feed_forward(image_mlp))

        text = text + text_gate_msa.tanh() * self.instruct_attn_norm(text_attn)
        text_mlp = self.instruct_ffn_norm1((1 + text_scale_mlp) * text_norm2 + text_shift_mlp)
        text = text + text_gate_mlp.tanh() * self.instruct_ffn_norm2(self.instruct_feed_forward(text_mlp))
        return image, text


class TimestepInstructionEmbedder(nn.Module):
    def __init__(self, dim: int, instruction_dim: int, eps: float):
        super().__init__()
        time_dim = min(dim, 1024)
        self.timestep_embedder = nn.ModuleDict(
            {"linear_1": nn.Linear(256, time_dim), "linear_2": nn.Linear(time_dim, time_dim)}
        )
        self.caption_embedder = nn.Sequential(nn.RMSNorm(instruction_dim, eps=eps), nn.Linear(instruction_dim, dim))

    def forward(self, timestep, instruction_emb):
        time_emb = timestep_embedding(timestep, scale=1000.0).to(instruction_emb.dtype)
        time_emb = self.timestep_embedder["linear_2"](F.silu(self.timestep_embedder["linear_1"](time_emb)))
        return time_emb, self.caption_embedder(instruction_emb)


class BooguDiT(nn.Module):
    def __init__(
        self,
        in_channels: int = 64,
        dim: int = 3360,
        num_heads: int = 28,
        num_kv_heads: int = 7,
        num_layers: int = 40,
        num_double_stream_layers: int = 8,
        num_refiner_layers: int = 2,
        instruction_dim: int = 4096,
        eps: float = 1e-5,
    ):
        super().__init__()
        block_args = (dim, num_heads, num_kv_heads, eps)
        self.x_embedder = nn.Linear(in_channels, dim)
        self.ref_image_patch_embedder = nn.Linear(in_channels, dim)
        self.image_index_embedding = nn.Parameter(torch.zeros(5, dim))
        self.time_caption_embed = TimestepInstructionEmbedder(dim, instruction_dim, eps)

        self.context_refiner = nn.ModuleList(
            TransformerBlock(*block_args, modulation=False) for _ in range(num_refiner_layers)
        )
        self.noise_refiner = nn.ModuleList(TransformerBlock(*block_args) for _ in range(num_refiner_layers))
        self.ref_image_refiner = nn.ModuleList(TransformerBlock(*block_args) for _ in range(num_refiner_layers))
        self.double_stream_layers = nn.ModuleList(
            DoubleStreamBlock(*block_args) for _ in range(num_double_stream_layers)
        )
        self.single_stream_layers = nn.ModuleList(
            TransformerBlock(*block_args) for _ in range(num_layers - num_double_stream_layers)
        )
        self.norm_out = AdaLayerNormOut(dim, in_channels)

    def forward(
        self,
        latents: torch.Tensor,
        reference: torch.Tensor,
        timestep: torch.Tensor,
        prompt_emb: torch.Tensor,
        grid_size: tuple[int, int],
        edit_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Predict the output of all image tokens, or of the edit tokens only if `edit_mask` is given.

        The noisy and the reference image share `grid_size`. The output is the negative velocity.
        """
        text_length, reference_length = prompt_emb.shape[1], reference.shape[1]
        text_ids = torch.arange(text_length, device=latents.device)[:, None].expand(-1, 3)
        reference_ids = grid_position_ids(text_length, grid_size, latents.device)
        latent_ids = grid_position_ids(text_length + max(grid_size), grid_size, latents.device)
        rotary = rotary_embedding(torch.cat([text_ids, reference_ids, latent_ids]))
        text_rotary, reference_rotary, latent_rotary = rotary.split(
            [text_length, reference_length, latents.shape[1]], dim=2
        )

        # Lightweight refiners process the three token groups separately and see all tokens
        time_emb, text = self.time_caption_embed(timestep, prompt_emb)
        for block in self.context_refiner:
            text = block(text, RegionAttention(text_rotary))
        noisy = self.x_embedder(latents)
        for block in self.noise_refiner:
            noisy = block(noisy, RegionAttention(latent_rotary), time_emb)
        reference = self.ref_image_patch_embedder(reference) + self.image_index_embedding[0]
        for block in self.ref_image_refiner:
            reference = block(reference, RegionAttention(reference_rotary), time_emb)

        # Spatial acceleration covers the trunk, i.e., all double-stream and single-stream blocks
        image = torch.cat([reference, noisy], dim=1)
        edit_index = None
        if edit_mask is not None:
            edit_index = reference_length + edit_mask.nonzero().flatten()
            image = image[:, edit_index]
        joint_attention = RegionAttention(rotary, text_length, edit_index, kv_cache)
        image_attention = RegionAttention(rotary[:, :, text_length:], 0, edit_index, kv_cache)

        for block_id, block in enumerate(self.double_stream_layers):
            image, text = block(image, text, joint_attention, image_attention, time_emb, block_id)
        tokens = torch.cat([text, image], dim=1)
        for block_id, block in enumerate(self.single_stream_layers):
            tokens = block(tokens, joint_attention, time_emb, ("single", block_id))

        tokens = self.norm_out(tokens, time_emb)[:, text_length:]
        return tokens if edit_mask is not None else tokens[:, reference_length:]
