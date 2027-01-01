"""FLUX VAE, shared by all three editing models."""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
from safetensors.torch import load_file
from torch import nn

FLUX_VAE_CONFIG = {
    "in_channels": 3,
    "out_channels": 3,
    "down_block_types": ("DownEncoderBlock2D",) * 4,
    "up_block_types": ("UpDecoderBlock2D",) * 4,
    "block_out_channels": (128, 256, 512, 512),
    "layers_per_block": 2,
    "latent_channels": 16,
    "scaling_factor": 0.3611,
    "shift_factor": 0.1159,
    "use_quant_conv": False,
    "use_post_quant_conv": False,
}


class ConvProjection(nn.Linear):
    """Linear projection computed as a 1 x 1 convolution.

    The original FLUX VAE computes its attention projections this way. The result is the same up to
    bfloat16 rounding, and this keeps the edited images of Step1X-Edit identical to those of the paper.
    """

    def forward(self, x):  # [B, H * W, C] of a square image
        x = x.transpose(1, 2).unflatten(2, (math.isqrt(x.shape[1]), -1))
        return F.conv2d(x, self.weight[:, :, None, None], self.bias).flatten(2).transpose(1, 2)


class FluxVAE:
    def __init__(self, path: Path, device: str, dtype: torch.dtype):
        """Load a Diffusers VAE directory or an original FLUX `.safetensors` checkpoint."""
        if path.is_dir():
            vae = AutoencoderKL.from_pretrained(path, torch_dtype=dtype)
        else:
            vae = AutoencoderKL(**FLUX_VAE_CONFIG)
            for module in (vae.encoder, vae.decoder):
                attention, dim = module.mid_block.attentions[0], FLUX_VAE_CONFIG["block_out_channels"][-1]
                attention.to_q, attention.to_k, attention.to_v, attention.to_out[0] = (
                    ConvProjection(dim, dim) for _ in range(4)
                )
            vae.load_state_dict(convert_ldm_vae_checkpoint(load_file(path), vae.config))
        self.vae = vae.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.scale, self.shift = vae.config.scaling_factor, vae.config.shift_factor

    def encode(self, image: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """Encode an image in [-1, 1]; sample the posterior if a generator is given, else take its mean."""
        posterior = self.vae.encode(image).latent_dist
        latents = posterior.mean if generator is None else posterior.sample(generator)
        return (latents - self.shift) * self.scale

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(latents / self.scale + self.shift).sample
