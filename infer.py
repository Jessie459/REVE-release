"""Edit one image with or without REVE."""

import argparse
from pathlib import Path

from PIL import Image

from reve import MODELS, REVEConfig, load_pipeline
from reve.latency import DiTTimer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="step1x-edit")
    parser.add_argument("--image", type=Path, required=True, help="reference image")
    parser.add_argument("--instruction", required=True, help="editing instruction")
    parser.add_argument("--output", type=Path, default=Path("output.png"))
    parser.add_argument("--baseline", action="store_true", help="run the unaccelerated model")
    parser.add_argument("--tau", type=float, default=REVEConfig.tau, help="region partitioning threshold")
    parser.add_argument("--gamma", type=float, default=REVEConfig.gamma, help="extrapolation strength")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    image = Image.open(args.image)
    pipeline = load_pipeline(args.model)
    pipeline.timer = DiTTimer()
    config = None if args.baseline else REVEConfig(tau=args.tau, gamma=args.gamma)
    edited = pipeline(image, args.instruction, config, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    edited.save(args.output)

    latency = pipeline.timer.summary()
    print(f"saved {args.output} ({latency['dit_calls']} DiT calls, {latency['dit_seconds']:.2f} s)")


if __name__ == "__main__":
    main()
