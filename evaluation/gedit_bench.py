"""GEdit-Bench samples.

`python -m evaluation.gedit_bench` downloads the benchmark and extracts its 606 English samples as
1024 x 1024 PNG files.
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from tqdm import tqdm


@dataclass(frozen=True)
class Sample:
    task: str
    key: str
    instruction: str
    image: Path  # reference image

    def path_in(self, directory: str | Path, suffix: str = ".png") -> Path:
        """Location of this sample's file in a directory with one subfolder per task."""
        return Path(directory) / self.task / f"{self.key}{suffix}"


def load_samples(root: str | Path) -> list[Sample]:
    root = Path(root)
    return [
        Sample(item["task_type"], item["key"], item["instruction"], root / item["image"])
        for item in json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    ]


def save_atomically(path: Path, save: Callable[..., None], **kwargs):
    """Save through a temporary file, so that an interrupted run leaves no incomplete result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    save(temporary, **kwargs)
    temporary.replace(path)


def main():
    from datasets import load_from_disk
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description="Download and extract GEdit-Bench.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/GEdit-Bench"))
    root = parser.parse_args().data_dir

    snapshot_download("stepfun-ai/GEdit-Bench", repo_type="dataset", local_dir=root)
    metadata = []
    for item in tqdm(load_from_disk(root), desc="GEdit-Bench"):
        if item["instruction_language"] != "en":
            continue
        image = Path("images") / item["task_type"] / f"{item['key']}.png"
        (root / image).parent.mkdir(parents=True, exist_ok=True)
        item["input_image"].resize((1024, 1024), Image.LANCZOS).save(root / image)
        metadata.append(
            {
                "key": item["key"],
                "task_type": item["task_type"],
                "instruction": item["instruction"],
                "image": str(image),
            }
        )
    (root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"prepared {len(metadata)} samples in {root}")


if __name__ == "__main__":
    main()
