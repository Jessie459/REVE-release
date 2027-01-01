"""Common part of the three instruction-based image editing pipelines."""

import math
from abc import ABC, abstractmethod

import numpy as np
import torch
from einops import rearrange
from PIL import Image

from ..config import REVEConfig
from ..latency import DiTTimer
from ..sampler import sample
from ..spatial_acceleration import KVCache

Condition = dict[str, torch.Tensor]


class EditingPipeline(ABC):
    """Instruction-based image editing with an optional REVE acceleration.

    Args:
        device: device of the DiT and the VAE.
        load_text_encoder: load the text encoder. It stays on the CPU except while encoding.
        load_generator: load the DiT and the VAE. Disable it to only precompute instruction embeddings.
    """

    guidance_scale: float
    patch_pattern = "b c (h ph) (w pw) -> b (h w) (c ph pw)"

    def __init__(self, device: str = "cuda", load_text_encoder: bool = True, load_generator: bool = True):
        self.device = device
        self.dtype = torch.bfloat16
        self.timer: DiTTimer | None = None
        self.text_encoder = None
        if load_text_encoder:
            self.load_text_encoder()
        if load_generator:
            self.load_generator()

    # ---------------------------------------------------------------- model-specific part

    @abstractmethod
    def load_text_encoder(self): ...

    @abstractmethod
    def load_generator(self): ...

    @abstractmethod
    def encode_instruction(self, instruction: str, image: Image.Image | None) -> Condition:
        """Embed one instruction together with the reference image."""

    @abstractmethod
    def timesteps(self, num_steps: int, num_tokens: int) -> torch.Tensor:
        """The num_steps + 1 decreasing timesteps from 1 to 0."""

    @abstractmethod
    def predict(self, latents, reference, t, condition, grid_size, edit_mask, kv_cache) -> torch.Tensor:
        """Run the DiT for one guidance branch and return the predicted velocity."""

    def initial_noise(self, shape: tuple[int, ...], seed: int) -> torch.Tensor:
        generator = torch.Generator("cpu").manual_seed(seed)
        return torch.randn(shape, generator=generator).to(self.device, self.dtype)

    def encode_reference(self, image: torch.Tensor, seed: int) -> torch.Tensor:
        return self.vae.encode(image)

    def guide(self, cond: torch.Tensor, uncond: torch.Tensor, guidance_scale: float, t: float) -> torch.Tensor:
        """Classifier-free guidance."""
        return uncond + guidance_scale * (cond - uncond)

    # ---------------------------------------------------------------- shared part

    @staticmethod
    def resize_input(image: Image.Image, resolution: int = 1024) -> Image.Image:
        return image.convert("RGB").resize((resolution, resolution), Image.LANCZOS)

    @torch.no_grad()
    def encode(self, instruction: str, image: Image.Image, negative_instruction: str = "") -> dict[str, Condition]:
        """Embed the instruction and the negative instruction, given the output of `resize_input`."""
        if self.text_encoder is None:
            raise RuntimeError("the pipeline was created without a text encoder")
        self.text_encoder.to(self.device)
        return {
            "cond": self.encode_instruction(instruction, image),
            "uncond": self.encode_instruction(negative_instruction, self.negative_image(image)),
        }

    def negative_image(self, image: Image.Image) -> Image.Image | None:
        """Reference image shown to the text encoder together with the negative instruction."""
        return image

    @torch.no_grad()
    def __call__(
        self,
        image: Image.Image,
        instruction: str = "",
        config: REVEConfig | None = None,
        *,
        negative_instruction: str = "",
        conditions: dict[str, Condition] | None = None,
        num_inference_steps: int = 28,
        guidance_scale: float | None = None,
        resolution: int = 1024,
        seed: int = 42,
    ) -> Image.Image:
        """Edit an image.

        Args:
            image: reference image. It is edited at `resolution` x `resolution` and the result is
                resized back to the input size.
            instruction: editing instruction.
            config: REVE hyperparameters; None runs the unaccelerated model.
            conditions: precomputed output of `encode`, used instead of the instructions.
            num_inference_steps: number of denoising steps; must match `config`.
        """
        if config is not None and config.num_inference_steps != num_inference_steps:
            raise ValueError("num_inference_steps differs from config.num_inference_steps")
        if resolution % 16 != 0:
            raise ValueError("resolution must be a multiple of 16")
        guidance_scale = self.guidance_scale if guidance_scale is None else guidance_scale

        input_size = image.size
        image = self.resize_input(image, resolution)
        if conditions is None:
            conditions = self.encode(instruction, image, negative_instruction)
            self.text_encoder.to("cpu")
            torch.cuda.empty_cache()
        conditions = {branch: self.to_device(condition) for branch, condition in conditions.items()}

        grid_size = (resolution // 16, resolution // 16)
        reference = self.patchify(self.encode_reference(self.preprocess(image), seed))
        latents = self.patchify(self.initial_noise((1, 16, resolution // 8, resolution // 8), seed))
        timesteps = self.timesteps(num_inference_steps, math.prod(grid_size))
        kv_caches = {branch: KVCache() if config is not None else None for branch in conditions}
        run_dit = self.timer or (lambda function, *args: function(*args))

        def predict_velocity(latents, step, edit_mask):
            t = timesteps[step - 1]
            velocities = {
                branch: run_dit(self.predict, latents, reference, t, condition, grid_size, edit_mask, kv_caches[branch])
                for branch, condition in conditions.items()
            }
            return self.guide(velocities["cond"], velocities["uncond"], guidance_scale, t.item())

        latents = sample(latents, reference, timesteps, predict_velocity, grid_size, config)
        output = self.postprocess(self.vae.decode(self.unpatchify(latents, grid_size)))
        return output.resize(input_size, Image.LANCZOS)

    def to_device(self, condition: Condition) -> Condition:
        return {
            name: tensor.to(self.device, self.dtype if tensor.is_floating_point() else None)
            for name, tensor in condition.items()
        }

    def patchify(self, latents: torch.Tensor) -> torch.Tensor:
        """[B, C, 2h, 2w] latents -> [B, h * w, 4C] image tokens."""
        return rearrange(latents, self.patch_pattern, ph=2, pw=2)

    def unpatchify(self, tokens: torch.Tensor, grid_size: tuple[int, int]) -> torch.Tensor:
        source, target = self.patch_pattern.split(" -> ")
        return rearrange(tokens, f"{target} -> {source}", h=grid_size[0], w=grid_size[1], ph=2, pw=2)

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        pixels = torch.from_numpy(np.array(image, dtype=np.float32)).to(self.device, self.dtype)
        return rearrange(pixels * (2 / 255) - 1, "h w c -> 1 c h w")

    def postprocess(self, output: torch.Tensor) -> Image.Image:
        pixels = rearrange((output + 1) * (255 / 2), "1 c h w -> h w c").clip(0, 255)
        return Image.fromarray(pixels.to("cpu", torch.uint8).numpy())


def shifted_timesteps(num_steps: int, num_tokens: int) -> torch.Tensor:
    """FLUX schedule with a resolution-dependent shift."""
    base_shift, max_shift, base_tokens, max_tokens = 0.5, 1.15, 256, 4096
    slope = (max_shift - base_shift) / (max_tokens - base_tokens)
    mu = num_tokens * slope + (base_shift - slope * base_tokens)
    timesteps = torch.linspace(1.0, 1.0 / num_steps, num_steps)
    timesteps = math.exp(mu) / (math.exp(mu) + (1 / timesteps - 1))
    return torch.cat([timesteps, torch.zeros(1)])
