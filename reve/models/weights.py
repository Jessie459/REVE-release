"""Checkpoint download, key conversion, and loading."""

import os
from collections.abc import Callable
from pathlib import Path

import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors import safe_open

StateDict = dict[str, torch.Tensor]


def model_directory(repo_id: str, allow_patterns: list[str] | None = None) -> Path:
    """Local directory of a Hugging Face repository.

    Uses `$REVE_MODEL_ROOT/<repo_id>` if it exists, and the Hugging Face cache otherwise.
    """
    model_root = os.environ.get("REVE_MODEL_ROOT")
    if model_root and (Path(model_root) / repo_id).is_dir():
        return Path(model_root) / repo_id
    return Path(snapshot_download(repo_id, allow_patterns=allow_patterns))


def load_weights(files: list[Path], device: str, prefix: str = "") -> StateDict:
    """Read the tensors whose names start with `prefix`, which is removed from the names."""
    state_dict = {}
    for file in files:
        with safe_open(file, framework="pt", device=str(device)) as weights:
            for name in weights.keys():
                if name.startswith(prefix):
                    state_dict[name[len(prefix) :]] = weights.get_tensor(name)
    return state_dict


def load_model(
    model_class: type[torch.nn.Module],
    files: list[Path],
    convert: Callable[[StateDict], StateDict] | None = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    prefix: str = "",
    **config,
) -> torch.nn.Module:
    """Build a model without allocating it twice and load its safetensors weights."""
    if not files:
        raise FileNotFoundError(f"no weight files found for {model_class.__name__}")
    with init_empty_weights():
        model = model_class(**config)
    state_dict = load_weights(files, device, prefix)
    if convert is not None:
        state_dict = convert(state_dict)
    model.load_state_dict(state_dict, assign=True)
    return model.to(device=device, dtype=dtype).eval().requires_grad_(False)


# Original FLUX naming (Step1X-Edit) -> FluxDiT
FLUX_MODULES = {
    "img_in": "x_embedder",
    "txt_in": "context_embedder",
    "time_in.in_layer": "time_embedder.timestep_embedder.0",
    "time_in.out_layer": "time_embedder.timestep_embedder.2",
    "vector_in.in_layer": "pooled_text_embedder.0",
    "vector_in.out_layer": "pooled_text_embedder.2",
    "final_layer.adaLN_modulation.1": "final_norm_out.linear",
    "final_layer.linear": "final_proj_out",
}
FLUX_BLOCK_MODULES = {
    "double_blocks": {
        "img_attn.norm.query_norm": "attn.norm_q_a",
        "img_attn.norm.key_norm": "attn.norm_k_a",
        "img_attn.qkv": "attn.a_to_qkv",
        "img_attn.proj": "attn.a_to_out",
        "img_mod.lin": "norm1_a.linear",
        "img_mlp.0": "ff_a.0",
        "img_mlp.2": "ff_a.2",
        "txt_attn.norm.query_norm": "attn.norm_q_b",
        "txt_attn.norm.key_norm": "attn.norm_k_b",
        "txt_attn.qkv": "attn.b_to_qkv",
        "txt_attn.proj": "attn.b_to_out",
        "txt_mod.lin": "norm1_b.linear",
        "txt_mlp.0": "ff_b.0",
        "txt_mlp.2": "ff_b.2",
    },
    "single_blocks": {
        "norm.query_norm": "norm_q_a",
        "norm.key_norm": "norm_k_a",
        "linear1": "to_qkv_mlp",
        "linear2": "proj_out",
        "modulation.lin": "norm.linear",
    },
}


def convert_step1x_dit(state_dict: StateDict) -> StateDict:
    converted = {}
    for key, tensor in state_dict.items():
        if key.startswith("connector."):  # loaded separately
            continue
        module, parameter = key.rsplit(".", 1)
        parameter = "weight" if parameter == "scale" else parameter
        if module in FLUX_MODULES:
            name = FLUX_MODULES[module]
        else:
            group, index, suffix = module.split(".", 2)
            prefix = "blocks" if group == "double_blocks" else "single_blocks"
            name = f"{prefix}.{index}.{FLUX_BLOCK_MODULES[group][suffix]}"
        converted[f"{name}.{parameter}"] = tensor
    return converted


# Diffusers naming (LongCat-Image-Edit) -> FluxDiT
DIFFUSERS_MODULES = {
    "x_embedder": "x_embedder",
    "context_embedder": "context_embedder",
    "time_embed.timestep_embedder.linear_1": "time_embedder.timestep_embedder.0",
    "time_embed.timestep_embedder.linear_2": "time_embedder.timestep_embedder.2",
    "norm_out.linear": "final_norm_out.linear",
    "proj_out": "final_proj_out",
}
DIFFUSERS_BLOCK_MODULES = {
    "transformer_blocks": {
        "norm1.linear": "norm1_a.linear",
        "norm1_context.linear": "norm1_b.linear",
        "attn.norm_q": "attn.norm_q_a",
        "attn.norm_k": "attn.norm_k_a",
        "attn.norm_added_q": "attn.norm_q_b",
        "attn.norm_added_k": "attn.norm_k_b",
        "attn.to_out.0": "attn.a_to_out",
        "attn.to_add_out": "attn.b_to_out",
        "ff.net.0.proj": "ff_a.0",
        "ff.net.2": "ff_a.2",
        "ff_context.net.0.proj": "ff_b.0",
        "ff_context.net.2": "ff_b.2",
    },
    "single_transformer_blocks": {
        "attn.norm_q": "norm_q_a",
        "attn.norm_k": "norm_k_a",
        "norm.linear": "norm.linear",
        "proj_out": "proj_out",
    },
}
# FluxDiT stores these separate Diffusers projections as one concatenated layer
DIFFUSERS_FUSED_MODULES = {
    "transformer_blocks": {
        "attn.a_to_qkv": ("attn.to_q", "attn.to_k", "attn.to_v"),
        "attn.b_to_qkv": ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"),
    },
    "single_transformer_blocks": {
        "to_qkv_mlp": ("attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp"),
    },
}


def convert_longcat_dit(state_dict: StateDict) -> StateDict:
    converted = {}
    for key, tensor in state_dict.items():
        module, parameter = key.rsplit(".", 1)
        if module in DIFFUSERS_MODULES:
            if module == "norm_out.linear":  # Diffusers stores (scale, shift), FluxDiT (shift, scale)
                scale, shift = tensor.chunk(2)
                tensor = torch.cat([shift, scale])
            converted[f"{DIFFUSERS_MODULES[module]}.{parameter}"] = tensor
            continue

        group, index, suffix = module.split(".", 2)
        prefix = f"{'blocks' if group == 'transformer_blocks' else 'single_blocks'}.{index}"
        if suffix in DIFFUSERS_BLOCK_MODULES[group]:
            converted[f"{prefix}.{DIFFUSERS_BLOCK_MODULES[group][suffix]}.{parameter}"] = tensor
            continue
        for fused, parts in DIFFUSERS_FUSED_MODULES[group].items():
            if suffix == parts[0]:
                tensors = [state_dict[f"{group}.{index}.{part}.{parameter}"] for part in parts]
                converted[f"{prefix}.{fused}.{parameter}"] = torch.cat(tensors)
    return converted


def convert_boogu_dit(state_dict: StateDict) -> StateDict:
    return {key.replace(".processor.", "."): tensor for key, tensor in state_dict.items()}
