from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize the prepared dataset")
    parser.add_argument("--data_dir", type=Path, default=Path("data/brain_tumor_clean"))
    parser.add_argument("--output_dir", type=Path, default=Path("artifacts/dataset"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = json.loads((args.data_dir / "dataset_report.json").read_text(encoding="utf-8"))
    classes = report["classes"]
    split_counts = report["prepared_class_split_counts"]

    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    bottom = [0] * len(classes)
    colors = {"train": "#3D8DFF", "val": "#6DCBF4", "test": "#9CA3AF"}
    for split in ("train", "val", "test"):
        values = [split_counts[class_name][split] for class_name in classes]
        axis.bar(classes, values, bottom=bottom, label=split.title(), color=colors[split])
        bottom = [a + b for a, b in zip(bottom, values)]
    axis.set_ylabel("Unique images")
    axis.set_title("Prepared leakage-free dataset by class and split")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.2)
    fig.savefig(args.output_dir / "class_distribution.png", dpi=180)
    plt.close(fig)

    rng = random.Random(args.seed)
    fig, axes = plt.subplots(len(classes), 3, figsize=(9, 10), constrained_layout=True)
    for row, class_name in enumerate(classes):
        candidates = sorted((args.data_dir / "test" / class_name).glob("*"))
        selected = rng.sample(candidates, 3)
        for column, path in enumerate(selected):
            with Image.open(path) as image:
                axes[row, column].imshow(image.convert("L"), cmap="gray")
            axes[row, column].axis("off")
            axes[row, column].set_title(class_name if column == 1 else "", fontsize=12)
    fig.suptitle("Representative MRI slices from the cleaned test split", fontsize=15)
    fig.savefig(args.output_dir / "sample_grid.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
