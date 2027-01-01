"""Qwen3-VL judge."""

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForImageTextToText, AutoProcessor

from reve.models.weights import model_directory


class Qwen3VL:
    def __init__(self, device: str = "cuda", repo_id: str = "Qwen/Qwen3-VL-8B-Instruct"):
        path = model_directory(repo_id)
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def generate(self, images: list[Image.Image], prompt: str) -> str:
        """Greedy answer to a prompt about the images."""
        content = [*({"type": "image", "image": image} for image in images), {"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages, image_patch_size=16)
        inputs = self.processor(text=[text], images=image_inputs, do_resize=False, return_tensors="pt")
        inputs = inputs.to(self.device)
        output = self.model.generate(**inputs, max_new_tokens=512, num_beams=1, do_sample=False)
        answer = output[:, inputs.input_ids.shape[1] :]
        return self.processor.batch_decode(answer, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
