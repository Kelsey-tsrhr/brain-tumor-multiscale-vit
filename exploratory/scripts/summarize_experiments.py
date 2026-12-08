from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_RUNS = [
    "baseline_resnet18",
    "baseline_vit_b16",
    "ablation_no_fusion",
    "ablation_no_rank",
    "proposed_multiscale_vit",
]
DISPLAY_NAMES = {
    "baseline_resnet18": "ResNet-18",
    "baseline_vit_b16": "ViT-B/16",
    "ablation_no_fusion": "Multi-scale, no fusion",
    "ablation_no_rank": "Multi-scale, no rank loss",
    "proposed_multiscale_vit": "Proposed full model",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize completed experiment runs")
    parser.add_argument("--runs_root", type=Path, default=Path("runs"))
    parser.add_argument("--output_dir", type=Path, default=Path("artifacts/results"))
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for run_name in args.runs:
        run_dir = args.runs_root / run_name
        metrics_path = run_dir / "test_metrics.json"
        config_path = run_dir / "config.json"
        if not metrics_path.is_file() or not config_path.is_file():
            raise FileNotFoundError(f"Incomplete run: {run_dir}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        intervals = metrics.get("confidence_intervals_95", {})
        rows.append(
            {
                "run": run_name,
                "model": DISPLAY_NAMES.get(run_name, run_name),
                "architecture": config["architecture"],
                "variant": config["variant"],
                "accuracy": metrics["accuracy"],
                "accuracy_ci_low": intervals.get("accuracy", [np.nan, np.nan])[0],
                "accuracy_ci_high": intervals.get("accuracy", [np.nan, np.nan])[1],
                "macro_precision": metrics["macro_precision"],
                "macro_recall_sensitivity": metrics["macro_recall_sensitivity"],
                "macro_specificity": metrics["macro_specificity"],
                "macro_f1": metrics["macro_f1"],
                "macro_f1_ci_low": intervals.get("macro_f1", [np.nan, np.nan])[0],
                "macro_f1_ci_high": intervals.get("macro_f1", [np.nan, np.nan])[1],
                "macro_auc_ovr": metrics["macro_auc_ovr"],
                "best_epoch": metrics["best_epoch"],
                "training_minutes": metrics["training_seconds"] / 60,
                "peak_gpu_memory_gib": metrics["peak_gpu_memory_bytes"] / 1024**3,
                "total_parameters_m": config["parameters"]["total"] / 1e6,
                "trainable_parameters_m": config["parameters"]["trainable"] / 1e6,
            }
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "experiment_comparison.csv", index=False, encoding="utf-8-sig")
    (args.output_dir / "experiment_comparison.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    labels = frame["model"].tolist()
    positions = np.arange(len(frame))
    colors = ["#6B7280", "#3D8DFF", "#A3A3A3", "#6DCBF4", "#111827"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    for axis, metric, low_key, high_key, title in (
        (axes[0], "accuracy", "accuracy_ci_low", "accuracy_ci_high", "Test accuracy"),
        (axes[1], "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "Test macro-F1"),
    ):
        values = frame[metric].to_numpy()
        lower = values - frame[low_key].to_numpy()
        upper = frame[high_key].to_numpy() - values
        bars = axis.bar(
            positions,
            values,
            color=colors[: len(frame)],
            yerr=np.vstack([lower, upper]),
            capsize=4,
        )
        axis.set_title(f"{title} with 95% bootstrap CI")
        axis.set_xticks(positions, labels, rotation=22, ha="right")
        axis.set_ylim(max(0, values.min() - 0.08), 1.01)
        axis.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.008,
                f"{value * 100:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    fig.savefig(args.output_dir / "experiment_comparison.png", dpi=180)
    plt.close(fig)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
