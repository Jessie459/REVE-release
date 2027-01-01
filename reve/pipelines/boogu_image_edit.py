"""Boogu-Image-0.1-Edit (https://github.com/boogu-project/Boogu-Image).

The instruction encoding is adapted from Boogu-Image, Apache-2.0.
"""

import math

import numpy as np
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from ..models.boogu_dit import BooguDiT
from ..models.vae import FluxVAE
from ..models.weights import convert_boogu_dit, load_model, model_directory
from .base import EditingPipeline

REPO_ID = "Boogu/Boogu-Image-0.1-Edit"

TIMESTEP_SHIFT = 1.15
MAX_TEXT_ENCODER_PIXELS = 384 * 384
MAX_TEXT_ENCODER_SIDE = 768

EDIT_PROMPT = "Describe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate."
GENERATION_PROMPT = "You are a helpful assistant that generates high-quality images based on user instructions. The instructions are as follows."


def shrink_image(image):
    """Shrink an image to the input size limits of the text encoder."""
    width, height = image.size
    ratio = min(1.0, MAX_TEXT_ENCODER_SIDE / max(width, height), math.sqrt(MAX_TEXT_ENCODER_PIXELS / (width * height)))
    return image.resize((int(width * ratio) // 16 * 16, int(height * ratio) // 16 * 16))


class BooguImageEditPipeline(EditingPipeline):
    guidance_scale = 5.0
    patch_pattern = "b c (h ph) (w pw) -> b (h w) (ph pw c)"

    def load_text_encoder(self):
        path = model_directory(REPO_ID, ["mllm/*"]) / "mllm"
        self.processor = AutoProcessor.from_pretrained(path)
        model = Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=self.dtype)
        self.text_encoder = model.model.to(self.dtype).eval()

    def load_generator(self):
        path = model_directory(REPO_ID, ["transformer/*", "vae/*"])
        weights = sorted((path / "transformer").glob("*.safetensors"))
        self.dit = load_model(BooguDiT, weights, convert_boogu_dit, self.device, self.dtype)
        self.vae = FluxVAE(path / "vae", self.device, self.dtype)

    def negative_image(self, image):
        return None  # the negative instruction is encoded without the reference image

    def encode_instruction(self, instruction, image):
        content = [{"type": "text", "text": instruction}]
        if image is not None:
            content.insert(0, {"type": "image", "image": shrink_image(image)})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": EDIT_PROMPT if image else GENERATION_PROMPT}]},
            {"role": "user", "content": content},
        ]
        inputs = self.processor.apply_chat_template(
            [messages], tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.device)
        return {"prompt_emb": self.text_encoder(**inputs).last_hidden_state}

    def initial_noise(self, shape, seed):
        generator = torch.Generator(self.device).manual_seed(seed)
        return torch.randn(shape, generator=generator, device=self.device).to(self.dtype)

    def encode_reference(self, image, seed):
        # Boogu-Image samples the VAE posterior instead of taking its mean
        return self.vae.encode(image, torch.Generator(self.device).manual_seed(seed))

    def timesteps(self, num_steps, num_tokens):
        t = 1 - np.linspace(0, 1, num_steps + 1, dtype=np.float32)
        t = math.exp(TIMESTEP_SHIFT) / (math.exp(TIMESTEP_SHIFT) + (1 / t.clip(1e-8) - 1))
        # Boogu-Image stores 1 - t; the round trip keeps its float32 rounding
        t = 1 - (1 - torch.from_numpy(t))
        t[-1] = 0.0
        return t

    def predict(self, latents, reference, t, condition, grid_size, edit_mask, kv_cache):
        # Boogu-Image runs time from noise (0) to image (1), so its output is the negative velocity
        timestep = (1 - t).reshape(1).to(self.device, self.dtype)
        return -self.dit(latents, reference, timestep, condition["prompt_emb"], grid_size, edit_mask, kv_cache)
