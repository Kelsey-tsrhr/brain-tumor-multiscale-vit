from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def _specificity_from_confusion(matrix: np.ndarray) -> np.ndarray:
    total = matrix.sum()
    values = []
    for class_id in range(matrix.shape[0]):
        true_positive = matrix[class_id, class_id]
        false_positive = matrix[:, class_id].sum() - true_positive
        false_negative = matrix[class_id, :].sum() - true_positive
        true_negative = total - true_positive - false_positive - false_negative
        denominator = true_negative + false_positive
        values.append(float(true_negative / denominator) if denominator else 0.0)
    return np.asarray(values)


def compute_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> dict:
    predictions = probabilities.argmax(axis=1)
    class_ids = np.arange(len(class_names))
    matrix = confusion_matrix(labels, predictions, labels=class_ids)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=class_ids, zero_division=0
    )
    specificity = _specificity_from_confusion(matrix)
    binary_labels = label_binarize(labels, classes=class_ids)
    try:
        auc_per_class = roc_auc_score(
            binary_labels, probabilities, average=None, multi_class="ovr"
        )
        macro_auc = float(np.mean(auc_per_class))
    except ValueError:
        auc_per_class = np.full(len(class_names), np.nan)
        macro_auc = float("nan")

    per_class = {}
    for index, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(precision[index]),
            "recall_sensitivity": float(recall[index]),
            "specificity": float(specificity[index]),
            "f1": float(f1[index]),
            "auc_ovr": float(auc_per_class[index]),
            "support": int(support[index]),
        }
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall_sensitivity": float(np.mean(recall)),
        "macro_specificity": float(np.mean(specificity)),
        "macro_f1": float(np.mean(f1)),
        "macro_auc_ovr": macro_auc,
        "sample_count": int(labels.shape[0]),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
    }


def bootstrap_confidence_intervals(
    labels: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    samples: int,
    seed: int,
) -> dict[str, list[float]]:
    if samples <= 0:
        return {}
    rng = np.random.default_rng(seed)
    values = {"accuracy": [], "macro_f1": [], "macro_auc_ovr": []}
    for _ in range(samples):
        indices = rng.integers(0, labels.shape[0], labels.shape[0])
        sampled_labels = labels[indices]
        if len(np.unique(sampled_labels)) != len(class_names):
            continue
        sampled = compute_metrics(sampled_labels, probabilities[indices], class_names)
        for key in values:
            values[key].append(sampled[key])
    return {
        key: [float(np.percentile(metric_values, 2.5)), float(np.percentile(metric_values, 97.5))]
        for key, metric_values in values.items()
        if metric_values
    }


def save_predictions(
    path: Path,
    paths: list[str],
    labels: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> None:
    predictions = probabilities.argmax(axis=1)
    rows = {
        "path": paths,
        "true_id": labels,
        "true_class": [class_names[index] for index in labels],
        "predicted_id": predictions,
        "predicted_class": [class_names[index] for index in predictions],
        "confidence": probabilities.max(axis=1),
        "correct": labels == predictions,
    }
    for index, class_name in enumerate(class_names):
        rows[f"prob_{class_name}"] = probabilities[:, index]
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def plot_confusion_matrix(
    path: Path, matrix: np.ndarray, class_names: list[str]
) -> None:
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=float),
        where=row_totals != 0,
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, values, title, value_format in (
        (axes[0], matrix, "Counts", "d"),
        (axes[1], normalized, "Row-normalized", ".2f"),
    ):
        image = axis.imshow(values, cmap="Blues", vmin=0)
        axis.set_title(title)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
        axis.set_yticks(range(len(class_names)), class_names)
        threshold = float(values.max()) / 2 if values.size else 0
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                value = values[row, column]
                label = format(int(value), value_format) if value_format == "d" else format(value, value_format)
                axis.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    color="white" if value > threshold else "black",
                )
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.suptitle("Test Confusion Matrix", fontsize=15)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_history(path: Path, history: list[dict]) -> None:
    frame = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    axes[0].plot(frame["epoch"], frame["train_loss"], label="Train")
    axes[0].plot(frame["epoch"], frame["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(frame["epoch"], frame["train_accuracy"], label="Train")
    axes[1].plot(frame["epoch"], frame["val_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)
