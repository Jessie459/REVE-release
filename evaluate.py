"""Evaluate the baseline and REVE results of one model on GEdit-Bench.

Reports SC and PQ (VIEScore with Qwen3-VL-8B), PSNR, SSIM, and LPIPS against the unaccelerated
results, and the DiT latency. Per-sample scores are written to <output_dir>/<model>/scores.csv.
"""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from tqdm import tqdm

from evaluation.fidelity import ImageFidelity
from evaluation.gedit_bench import load_samples
from evaluation.qwen3_vl import Qwen3VL
from evaluation.viescore import JudgeError, VIEScore

RUNS = ("baseline", "reve")
METRICS = ("SC", "PQ", "PSNR", "SSIM", "LPIPS", "Latency")


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def read_latency(path: Path) -> dict[tuple[str, str], float]:
    with path.open(newline="") as file:
        return {(row["task"], row["key"]): float(row["dit_seconds"]) for row in csv.DictReader(file)}


def finite_mean(values) -> float:
    """Mean without failed judgements and the infinite PSNR of identical images."""
    values = [value for value in values if value is not None and np.isfinite(value)]
    return mean(values) if values else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("data/GEdit-Bench"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    model_dir = args.output_dir / args.model
    samples = load_samples(args.data_dir)
    for run in RUNS:
        missing = sum(not sample.path_in(model_dir / run).is_file() for sample in samples)
        if missing:
            parser.error(f"{missing} of {len(samples)} images are missing in {model_dir / run}; run run_benchmark.py")
    viescore, image_fidelity = VIEScore(Qwen3VL()), ImageFidelity()

    rows = []
    for run in RUNS:
        latency = read_latency(model_dir / run / "latency.csv")
        for sample in tqdm(samples, desc=run):
            edited = load_image(sample.path_in(model_dir / run))
            row = {"run": run, "task": sample.task, "key": sample.key, **dict.fromkeys(METRICS)}
            row["Latency"] = latency[sample.task, sample.key]
            try:
                row.update(viescore(load_image(sample.image), edited, sample.instruction))
            except JudgeError as error:
                print(f"{sample.task}/{sample.key}: {error}")
            if run != "baseline":
                row.update(image_fidelity(edited, load_image(sample.path_in(model_dir / "baseline"))))
            rows.append(row)

    with (model_dir / "scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["run", "task", "key", *METRICS])
        writer.writeheader()
        writer.writerows(rows)

    means = {
        run: {metric: finite_mean(row[metric] for row in rows if row["run"] == run) for metric in METRICS}
        for run in RUNS
    }
    print(f"{'':10}" + "".join(f"{metric:>9}" for metric in (*METRICS, "Speedup")))
    for run, values in means.items():
        speedup = means["baseline"]["Latency"] / values["Latency"]
        cells = ("-" if np.isnan(value) else f"{value:.3f}" for value in (*values.values(), speedup))
        print(f"{run:10}" + "".join(f"{cell:>9}" for cell in cells))


if __name__ == "__main__":
    main()
