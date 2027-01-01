"""Precompute the instruction embeddings of GEdit-Bench, so that the text encoder and the DiT never
need to share the GPU."""

import argparse
from functools import partial
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from evaluation.gedit_bench import load_samples, save_atomically
from reve import MODELS, load_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("data/GEdit-Bench"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    embedding_dir = args.output_dir / args.model / "embeddings"
    samples = [s for s in load_samples(args.data_dir) if not s.path_in(embedding_dir, ".pt").is_file()]
    if not samples:
        return

    pipeline = load_pipeline(args.model, load_generator=False)
    for sample in tqdm(samples, desc="instructions"):
        conditions = pipeline.encode(sample.instruction, pipeline.resize_input(Image.open(sample.image)))
        conditions = {
            branch: {name: tensor.cpu() for name, tensor in condition.items()}
            for branch, condition in conditions.items()
        }
        save_atomically(sample.path_in(embedding_dir, ".pt"), partial(torch.save, conditions))


if __name__ == "__main__":
    main()
