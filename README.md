<div align="center">

# REVE: Region-Aware Velocity Extrapolation<br>for Accelerated Image Editing

**ICLR 2027**

Jingxuan He, Siyu Xu, Yunke Wang, Chang Xu

[![arXiv](https://img.shields.io/badge/arXiv-2612.07412-b31b1b.svg)](https://arxiv.org/abs/2612.07412)
[![Project Page](https://img.shields.io/badge/REVE-Project%20Page-007969.svg)](https://jessie459.github.io/REVE-release/)

</div>

REVE is a training-free framework that accelerates the diffusion transformer (DiT) of instruction-based
image editing models by 2.5–2.7×. Given only an image and an instruction, it finds the regions being
edited during denoising, without a user-provided mask. At skipped timesteps, it **reuses** the previous
velocities (the model's outputs) in non-edit regions to preserve their content, and **extrapolates** them
in edit regions to preserve fine detail.

<p align="center"><img src="assets/teaser.png" width="95%"></p>

## Method

<p align="center"><img src="assets/framework.png" width="95%"></p>

Every denoising step is one of three types:

| Step type | Steps | Velocities of edit tokens | Velocities of non-edit tokens |
|---|---|---|---|
| Full-image evaluation | 1–6, 16, 27, 28 | computed by the DiT | computed by the DiT |
| Edit-region evaluation | 9, 12, 20, 24 | computed by the DiT | reused |
| Skipped timestep | all others | extrapolated | reused |

With this default schedule, which is used for all supported models, 28 steps take 26 DiT evaluations
instead of 56 (classifier-free guidance needs two per step). Edit-region evaluations are also faster than
full-image ones, because only edit tokens are computed and the keys and values of all other image tokens
come from a cache.

The table below shows where to find each part of the method in the code.

| Component | Paper | Code |
|---|---|---|
| Sampling loop | Algorithm 1 | [`reve/sampler.py`](reve/sampler.py) |
| Region partitioning by velocity agreement | Sec. 4.1 | [`reve/region_partitioning.py`](reve/region_partitioning.py) |
| Spatial acceleration with a key-value cache | Sec. 4.2 | [`reve/spatial_acceleration.py`](reve/spatial_acceleration.py) |
| Temporally adaptive velocity extrapolation | Sec. 4.3 | [`reve/temporal_acceleration.py`](reve/temporal_acceleration.py) |
| Schedule and hyperparameters | Sec. 5.1 | [`reve/config.py`](reve/config.py) |

## Installation

```bash
conda create -n reve python=3.10 -y && conda activate reve
pip install -r requirements.txt
```

An NVIDIA GPU with bfloat16 support is required. Model weights are downloaded from Hugging Face on first
use. To use local copies instead, set `REVE_MODEL_ROOT` to a directory that contains them under their
Hugging Face names, e.g. `$REVE_MODEL_ROOT/Qwen/Qwen2.5-VL-7B-Instruct`.

| `--model` | Weights | Peak GPU memory, `infer.py` | Peak GPU memory, `run_benchmark.py` |
|---|---|---|---|
| `step1x-edit` | [Step1X-Edit v1.1](https://huggingface.co/stepfun-ai/Step1X-Edit), [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | 40 GiB | 40 GiB |
| `boogu-image-edit` | [Boogu-Image-0.1-Edit](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit) | 36 GiB | 28 GiB |
| `longcat-image-edit` | [LongCat-Image-Edit](https://huggingface.co/meituan-longcat/LongCat-Image-Edit) | 29 GiB | 23 GiB |

## Edit an image

### Command line

```bash
# With REVE
python infer.py --model step1x-edit --image path/to/your_image.png \
    --instruction "your editing instruction" --output output.png

# Without REVE (the unaccelerated model)
python infer.py --model step1x-edit --image path/to/your_image.png \
    --instruction "your editing instruction" --output output_baseline.png --baseline
```

### Python

```python
from PIL import Image
from reve import REVEConfig, load_pipeline

pipeline = load_pipeline("step1x-edit")
image = Image.open("path/to/your_image.png")
instruction = "your editing instruction"

# With REVE
edited = pipeline(image, instruction, REVEConfig())
edited.save("output.png")

# Without REVE (the unaccelerated model)
baseline = pipeline(image, instruction, None)
baseline.save("output_baseline.png")
```

### Hyperparameters

REVE has two main hyperparameters. Set them with `--tau` and `--gamma` in `infer.py`, or with
`REVEConfig(tau=..., gamma=...)` in Python. The defaults are used for all models.

- `tau` (default 0.82) is the region partitioning threshold, between 0 and 1. Tokens whose predicted
  velocity agrees less than this with the velocity that would restore the reference image are edit tokens.
  A larger `tau` enlarges the edit region.
- `gamma` (default 0.5) controls the extrapolation weight α(t) = (1 − t)^γ, where t runs from 1 (noise) to
  0 (image). A larger `gamma` weakens the extrapolation.

## GEdit-Bench

```bash
# Download the benchmark and extract its 606 English samples to data/GEdit-Bench
python -m evaluation.gedit_bench

# Precompute instruction embeddings, then run the unaccelerated model and REVE
python encode_instructions.py --model step1x-edit
python run_benchmark.py --model step1x-edit --baseline
python run_benchmark.py --model step1x-edit

# Print the metrics below and save per-sample scores
python evaluate.py --model step1x-edit
```

Results are saved in `outputs/<model>/`, and interrupted encoding and benchmark runs resume where they
stopped. Encoding and evaluation need less than 20 GiB of GPU memory. The full benchmark gives:

| Model | SC ↑ | PQ ↑ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Latency (s) ↓ | Speedup ↑ |
|---|---|---|---|---|---|---|---|
| Step1X-Edit v1.1 | 8.287 | 8.107 | – | – | – | 79.11 | 1.00× |
| + REVE | 8.238 | 8.050 | 31.79 | 0.947 | 0.049 | 29.47 | 2.68× |
| Boogu-Image-0.1-Edit | 8.467 | 7.894 | – | – | – | 97.40 | 1.00× |
| + REVE | 8.408 | 7.855 | 33.72 | 0.959 | 0.033 | 36.76 | 2.65× |
| LongCat-Image-Edit | 8.528 | 8.233 | – | – | – | 36.17 | 1.00× |
| + REVE | 8.517 | 8.186 | 30.77 | 0.936 | 0.049 | 14.25 | 2.54× |

- **SC** (semantic consistency) and **PQ** (perceptual quality) are VIEScore ratings from 0 to 10 by
  [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).
- **PSNR**, **SSIM**, and **LPIPS** compare the results of REVE with those of the unaccelerated model.
- **Latency** is the total time of all DiT evaluations per image, averaged over benchmark images. We used a
  48 GB version of the RTX 4090 for Step1X-Edit and a 40 GB A100 for the other two models.

## Citation

```bibtex
@misc{he2026reve,
  title         = {{REVE}: Region-Aware Velocity Extrapolation for Accelerated Image Editing},
  author        = {Jingxuan He and Siyu Xu and Yunke Wang and Chang Xu},
  year          = {2026},
  eprint        = {2612.07412},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.07412}
}
```

## Acknowledgements

Our code is built upon [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), and we use the
image editing models [Step1X-Edit](https://github.com/stepfun-ai/Step1X-Edit),
[Boogu-Image](https://github.com/boogu-project/Boogu-Image), and
[LongCat-Image](https://github.com/meituan-longcat/LongCat-Image). We sincerely thank the authors for their
excellent work and for making it open source.
