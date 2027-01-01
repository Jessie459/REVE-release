"""Step1X-Edit v1.1 (https://github.com/stepfun-ai/Step1X-Edit).

The instruction encoding is adapted from Step1X-Edit and DiffSynth-Studio, Apache-2.0.
"""

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from ..models.flux_dit import FluxDiT
from ..models.step1x_connector import Step1XConnector
from ..models.vae import FluxVAE
from ..models.weights import convert_step1x_dit, load_model, model_directory
from .base import EditingPipeline, shifted_timesteps

REPO_ID = "stepfun-ai/Step1X-Edit"
TEXT_ENCODER_REPO_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

MAX_TEXT_TOKENS = 640
NUM_TEMPLATE_TOKENS = 217  # leading tokens of the chat template, dropped from the embeddings
VISION_END_TOKEN = 151653
LEFT_QUOTE_TOKEN, RIGHT_QUOTE_TOKEN = 2073, 854

PROMPT_PREFIX = """Given a user prompt, generate an "Enhanced prompt" that provides detailed visual descriptions suitable for image generation. Evaluate the level of detail in the user prompt:
- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, and spatial relationships to create vivid and concrete scenes.
- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.\n
Here are examples of how to transform or refine prompts:
- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.
- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus passing by towering glass skyscrapers.\n
Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:
User Prompt:"""


def split_quoted_characters(text: str) -> list[str]:
    """Split quoted text into single characters, so that text to be rendered is tokenized per character.

    Quotes in the first 155 characters belong to the chat template and are ignored.
    """
    text = text.replace("“", '"').replace("”", '"').replace("'", '"')
    pieces, plain, in_quotes = [], "", False
    for index, character in enumerate(text):
        if character == '"' and index > 155:
            plain += character
            if not in_quotes:
                pieces.append(plain)
                plain = ""
            in_quotes = not in_quotes
        elif in_quotes:
            pieces.append(f"“{character}”")
        else:
            plain += character
    if plain:
        pieces.append(plain)
    return pieces


class Step1XEditPipeline(EditingPipeline):
    guidance_scale = 6.0

    def load_text_encoder(self):
        path = model_directory(TEXT_ENCODER_REPO_ID)
        self.processor = AutoProcessor.from_pretrained(path, min_pixels=256 * 28 * 28, max_pixels=324 * 28 * 28)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, dtype=self.dtype)
        self.text_encoder = model.model.to(self.dtype).eval()

    def load_generator(self):
        weights, vae = "step1x-edit-v1p1-official.safetensors", "vae.safetensors"
        path = model_directory(REPO_ID, [weights, vae])
        self.dit = load_model(FluxDiT, [path / weights], convert_step1x_dit, self.device, self.dtype)
        self.connector = load_model(
            Step1XConnector, [path / weights], None, self.device, self.dtype, prefix="connector."
        )
        self.vae = FluxVAE(path / vae, self.device, self.dtype)

    def tokenize(self, text: str) -> torch.Tensor:
        tokens = []
        for piece in split_quoted_characters(text):
            ids = self.processor(text=piece, return_tensors="pt").input_ids[0]
            if ids[0] == LEFT_QUOTE_TOKEN and ids[-1] == RIGHT_QUOTE_TOKEN:
                ids = ids[1:-1]
            tokens.append(ids)
        return torch.cat(tokens)

    def encode_instruction(self, instruction, image):
        content = [
            {"type": "text", "text": PROMPT_PREFIX},
            {"type": "image", "image": image},
            {"type": "text", "text": instruction},
        ]
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, add_vision_id=True
        )
        inputs = self.processor(text=[text], images=[image], return_tensors="pt")

        # Keep the expanded image tokens and replace what follows by the per-character tokenization
        expanded, split = inputs.input_ids[0], self.tokenize(text)
        image_end = (expanded == VISION_END_TOKEN).nonzero()[0, 0]
        split_image_end = (split == VISION_END_TOKEN).nonzero()[0, 0]
        input_ids = torch.cat([expanded[:image_end], split[split_image_end:]])[None].to(self.device)

        hidden_states = self.text_encoder(
            input_ids=input_ids,
            attention_mask=(input_ids > 0).long(),  # as in Step1X-Edit, although token 0 is "!"
            pixel_values=inputs.pixel_values.to(self.device),
            image_grid_thw=inputs.image_grid_thw.to(self.device),
        ).last_hidden_state
        hidden_states = hidden_states[:, NUM_TEMPLATE_TOKENS:][:, :MAX_TEXT_TOKENS]

        length = hidden_states.shape[1]
        prompt_emb = hidden_states.new_zeros(1, MAX_TEXT_TOKENS, hidden_states.shape[-1])
        prompt_emb[:, :length] = hidden_states
        mask = torch.arange(MAX_TEXT_TOKENS, device=self.device)[None] < length
        return {"prompt_emb": prompt_emb, "mask": mask.long()}

    def initial_noise(self, shape, seed):
        # sampled directly in bfloat16, unlike in the other pipelines
        generator = torch.Generator("cpu").manual_seed(seed)
        return torch.randn(shape, generator=generator, dtype=self.dtype).to(self.device)

    def timesteps(self, num_steps, num_tokens):
        return shifted_timesteps(num_steps, num_tokens)

    def predict(self, latents, reference, t, condition, grid_size, edit_mask, kv_cache):
        timestep = (t * 1000).reshape(1).to(self.device, self.dtype)
        prompt_emb, pooled_prompt_emb = self.connector(condition["prompt_emb"], timestep / 1000, condition["mask"])
        position_ids = self.position_ids(prompt_emb.shape[1], grid_size)
        return self.dit(latents, reference, timestep, prompt_emb, position_ids, pooled_prompt_emb, edit_mask, kv_cache)

    def position_ids(self, text_length: int, grid_size: tuple[int, int]) -> torch.Tensor:
        rows, columns = torch.meshgrid(torch.arange(grid_size[0]), torch.arange(grid_size[1]), indexing="ij")
        noisy = torch.stack([torch.zeros_like(rows), rows, columns], dim=-1).flatten(0, 1)
        text = torch.zeros(text_length, 3, dtype=noisy.dtype)
        return torch.cat([text, noisy, noisy + 1])[None].to(self.device)

    def guide(self, cond, uncond, guidance_scale, t):
        """Classifier-free guidance with a damped guidance direction at high noise levels."""
        direction = cond - uncond
        if t > 0.93:
            norm = direction.float().norm(dim=2, keepdim=True)
            direction = direction / norm.pow(0.4).clamp_min(1.0).to(direction.dtype)
        return uncond + guidance_scale * direction
