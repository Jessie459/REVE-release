"""Edit all images of GEdit-Bench with the unaccelerated model or with REVE.

Run encode_instructions.py first. Images and DiT latencies are written to
<output_dir>/<model>/<baseline or reve>/. Finished samples are skipped.
"""

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from evaluation.gedit_bench import load_samples, save_atomically
from reve import MODELS, REVEConfig, load_pipeline
from reve.latency import DiTTimer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--baseline", action="store_true", help="run the unaccelerated model")
    parser.add_argument("--data_dir", type=Path, default=Path("data/GEdit-Bench"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    config = None if args.baseline else REVEConfig()
    model_dir = args.output_dir / args.model
    run_dir = model_dir / ("baseline" if args.baseline else "reve")
    samples = [sample for sample in load_samples(args.data_dir) if not sample.path_in(run_dir).is_file()]
    if not samples:
        return

    pipeline = load_pipeline(args.model, load_text_encoder=False)
    pipeline.timer = DiTTimer()
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "latency.csv").open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["task", "key", "dit_calls", "dit_seconds"])
        if file.tell() == 0:
            writer.writeheader()
            file.flush()
        for sample in tqdm(samples, desc=run_dir.name):
            conditions = torch.load(sample.path_in(model_dir / "embeddings", ".pt"), weights_only=True)
            pipeline.timer.reset()
            edited = pipeline(Image.open(sample.image), config=config, conditions=conditions)
            writer.writerow({"task": sample.task, "key": sample.key, **pipeline.timer.summary()})
            file.flush()
            save_atomically(sample.path_in(run_dir), edited.save, format="PNG")


if __name__ == "__main__":
    main()
