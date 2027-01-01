"""LongCat-Image-Edit (https://github.com/meituan-longcat/LongCat-Image).

The instruction encoding is adapted from LongCat-Image, Apache-2.0.
"""

import re

import torch
from PIL import Image
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2Tokenizer,
    Qwen2VLProcessor,
)

from ..models.flux_dit import FluxDiT
from ..models.vae import FluxVAE
from ..models.weights import convert_longcat_dit, load_model, model_directory
from .base import EditingPipeline, shifted_timesteps

REPO_ID = "meituan-longcat/LongCat-Image-Edit"

MAX_TEXT_TOKENS = 512
IMAGE_TOKEN = "<|image_pad|>"
PROMPT_PREFIX = (
    "<|im_start|>system\nAs an image editing expert, first analyze the content and attributes of "
    "the input image(s). Then, based on the user's editing instructions, clearly and precisely "
    "determine how to modify the given image(s), ensuring that only the specified parts are "
    "altered and all other aspects remain consistent with the original(s).<|im_end|>\n"
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
)
PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

APOSTROPHE = re.compile(r"(?<=[a-zA-Z])'(?=[a-zA-Z])")
PLACEHOLDER = "\0"
QUOTED = re.compile("|".join(f"{o}[^{o}{c}]*?{c}" for o, c in ("''", '""', "‘’", "“”")))


def split_quoted_text(text: str) -> list[tuple[str, bool]]:
    """Split text into (piece, is_quoted); apostrophes inside words are not quotation marks."""
    text = APOSTROPHE.sub(PLACEHOLDER, text)
    pieces = [piece for piece in re.split(f"({QUOTED.pattern})", text) if piece]
    return [(piece.replace(PLACEHOLDER, "'"), QUOTED.match(piece) is not None) for piece in pieces]


class LongCatImageEditPipeline(EditingPipeline):
    guidance_scale = 4.5

    def load_text_encoder(self):
        path = model_directory(REPO_ID)
        self.tokenizer = Qwen2Tokenizer.from_pretrained(path / "tokenizer")
        self.processor = Qwen2VLProcessor.from_pretrained(path / "text_processor")
        self.text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path / "text_encoder", dtype=self.dtype
        ).eval()

    def load_generator(self):
        path = model_directory(REPO_ID, ["transformer/*", "vae/*"])
        self.dit = load_model(
            FluxDiT,
            sorted((path / "transformer").glob("*.safetensors")),
            convert_longcat_dit,
            self.device,
            self.dtype,
            num_blocks=10,
            num_single_blocks=20,
            context_dim=3584,
            pooled_context_dim=None,
        )
        self.vae = FluxVAE(path / "vae", self.device, self.dtype)

    def tokenize(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def encode_instruction(self, instruction, image):
        # the text encoder sees the reference image at half resolution
        image = image.resize((image.width // 2, image.height // 2), Image.LANCZOS)
        vision = self.processor.image_processor(images=image, return_tensors="pt")
        num_image_tokens = int(vision["image_grid_thw"].prod()) // self.processor.image_processor.merge_size**2

        # quoted text is tokenized per character
        tokens = []
        for piece, is_quoted in split_quoted_text(instruction):
            for part in piece if is_quoted else [piece]:
                tokens.extend(self.tokenize(part))
        padded = self.tokenizer.pad(
            {"input_ids": [tokens[:MAX_TEXT_TOKENS]]},
            max_length=MAX_TEXT_TOKENS,
            padding="max_length",
            return_attention_mask=True,
            return_tensors="pt",
        )
        prefix = self.tokenize(PROMPT_PREFIX.replace(IMAGE_TOKEN, IMAGE_TOKEN * num_image_tokens))
        suffix = self.tokenize(PROMPT_SUFFIX)

        def surround(ids: torch.Tensor, before, after) -> torch.Tensor:
            return torch.cat([ids.new_tensor(before), ids[0], ids.new_tensor(after)])[None].to(self.device)

        hidden_states = self.text_encoder(
            input_ids=surround(padded.input_ids, prefix, suffix),
            attention_mask=surround(padded.attention_mask, [1] * len(prefix), [1] * len(suffix)),
            pixel_values=vision["pixel_values"].to(self.device),
            image_grid_thw=vision["image_grid_thw"].to(self.device),
            output_hidden_states=True,
        ).hidden_states[-1]
        start = prefix.index(self.tokenizer.convert_tokens_to_ids("<|vision_start|>"))
        return {"prompt_emb": hidden_states[:, start : -len(suffix)]}

    def timesteps(self, num_steps, num_tokens):
        return shifted_timesteps(num_steps, num_tokens)

    def predict(self, latents, reference, t, condition, grid_size, edit_mask, kv_cache):
        timestep = (t * 1000).reshape(1).to(self.device, self.dtype)
        prompt_emb = condition["prompt_emb"]
        position_ids = self.position_ids(prompt_emb.shape[1], grid_size)
        return self.dit(latents, reference, timestep, prompt_emb, position_ids, edit_mask=edit_mask, kv_cache=kv_cache)

    def position_ids(self, text_length: int, grid_size: tuple[int, int]) -> torch.Tensor:
        """The first axis separates the modalities: instruction 0, noisy image 1, reference image 2."""
        text = torch.arange(text_length)
        text = torch.stack([torch.zeros_like(text), text, text], dim=-1)
        rows, columns = torch.meshgrid(torch.arange(grid_size[0]), torch.arange(grid_size[1]), indexing="ij")
        rows, columns = rows + text_length, columns + text_length
        images = [torch.stack([torch.full_like(rows, i), rows, columns], dim=-1).flatten(0, 1) for i in (1, 2)]
        return torch.cat([text, *images])[None].to(self.device)
