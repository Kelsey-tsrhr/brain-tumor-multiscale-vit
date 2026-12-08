from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from brain_tumor.data import IMAGENET_MEAN, IMAGENET_STD
from brain_tumor.models import MultiScaleViT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visual analysis for the full model")
    parser.add_argument(
        "--run_dir", type=Path, default=Path("runs/proposed_multiscale_vit")
    )
    parser.add_argument(
        "--data_dir", type=Path, default=Path("data/brain_tumor_clean")
    )
    parser.add_argument("--output_dir", type=Path, default=Path("artifacts/analysis"))
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


def build_model(
    config: dict,
    class_count: int,
    device: torch.device,
    checkpoint_path: Path,
) -> MultiScaleViT:
    trainable_blocks = config.get("trainable_blocks", 2)
    trainable_blocks = None if trainable_blocks == -1 else trainable_blocks
    model = MultiScaleViT(
        num_classes=class_count,
        pretrained=False,
        decoder_channels=config.get("decoder_channels", 128),
        fusion_dropout=config.get("fusion_dropout", 0.1),
        use_fusion=config.get("variant") != "no_fusion",
        trainable_blocks=trainable_blocks,
        gradient_checkpointing=False,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    class_names = config["class_names"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = config.get("image_size", 224)
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    dataset = ImageFolder(str(args.data_dir / "test"), transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    model = build_model(
        config,
        len(class_names),
        device,
        args.run_dir / "best_checkpoint.pt",
    )

    embeddings, labels, predictions = [], [], []
    with torch.inference_mode():
        for images, batch_labels in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                output = model(images)
                pooled = F.adaptive_avg_pool2d(output["features"][-1], 1).flatten(1)
            embeddings.append(pooled.float().cpu().numpy())
            labels.append(batch_labels.numpy())
            predictions.append(output["logits"].argmax(dim=1).cpu().numpy())
    embedding_array = np.concatenate(embeddings)
    label_array = np.concatenate(labels)
    prediction_array = np.concatenate(predictions)
    np.savez_compressed(
        args.output_dir / "test_embeddings.npz",
        embeddings=embedding_array,
        labels=label_array,
        predictions=prediction_array,
    )

    standardized = StandardScaler().fit_transform(embedding_array)
    pca_dimensions = min(50, standardized.shape[1], standardized.shape[0] - 1)
    reduced = PCA(n_components=pca_dimensions, random_state=42).fit_transform(standardized)
    coordinates = TSNE(
        n_components=2,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        random_state=42,
        max_iter=1000,
    ).fit_transform(reduced)
    fig, axis = plt.subplots(figsize=(8, 6.5), constrained_layout=True)
    colors = ["#3D8DFF", "#E05260", "#22A06B", "#8B5CF6"]
    for class_id, class_name in enumerate(class_names):
        mask = label_array == class_id
        axis.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=18,
            alpha=0.72,
            label=class_name,
            color=colors[class_id],
            edgecolors="none",
        )
    axis.set_title("t-SNE of fused full-resolution test features")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.legend(frameon=False, markerscale=1.4)
    fig.savefig(args.output_dir / "tsne_features.png", dpi=180)
    plt.close(fig)

    predictions_frame = pd.read_csv(args.run_dir / "test_predictions.csv")
    selected_rows = []
    for class_name in class_names:
        candidates = predictions_frame[
            (predictions_frame["true_class"] == class_name)
            & (predictions_frame["correct"] == True)
        ].sort_values("confidence", ascending=False)
        selected_rows.append(candidates.iloc[0])

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    fig, axes = plt.subplots(2, len(class_names), figsize=(14, 7), constrained_layout=True)
    for column, row in enumerate(selected_rows):
        path = Path(row["path"])
        with Image.open(path) as source:
            original = source.convert("RGB").resize((image_size, image_size))
            input_tensor = transform(source.convert("RGB")).unsqueeze(0).to(device)
        input_tensor.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        output = model(input_tensor)
        predicted_id = int(output["logits"].argmax(dim=1))
        output["logits"][0, predicted_id].backward()
        saliency = input_tensor.grad.detach().abs().amax(dim=1, keepdim=True)
        saliency = F.avg_pool2d(saliency, kernel_size=9, stride=1, padding=4)
        saliency = saliency[0, 0].cpu().numpy()
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)

        axes[0, column].imshow(original, cmap="gray")
        axes[0, column].axis("off")
        axes[0, column].set_title(class_names[column])
        axes[1, column].imshow(original, cmap="gray")
        axes[1, column].imshow(saliency, cmap="magma", alpha=0.52)
        axes[1, column].axis("off")
        axes[1, column].set_title(
            f"Pred: {class_names[predicted_id]} ({float(row['confidence']):.3f})",
            fontsize=10,
        )
    fig.suptitle("Input-gradient saliency for high-confidence correct predictions", fontsize=15)
    fig.savefig(args.output_dir / "saliency_maps.png", dpi=180)
    plt.close(fig)

    metrics = json.loads((args.run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    head_values = metrics["head_accuracies_coarse_to_fine"]
    fig, axis = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    bars = axis.bar(
        ["Quarter scale", "Half scale", "Full scale"],
        head_values,
        color=["#B8BCC4", "#6DCBF4", "#3D8DFF"],
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Test accuracy")
    axis.set_title("Progressive diagnostic-head accuracy")
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, head_values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value * 100:.2f}%",
            ha="center",
        )
    fig.savefig(args.output_dir / "progressive_heads.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
