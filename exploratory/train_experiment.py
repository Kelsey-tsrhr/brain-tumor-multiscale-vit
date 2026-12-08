from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torchvision

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".torch"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from brain_tumor.data import build_dataloaders
from brain_tumor.engine import evaluate, train_one_epoch
from brain_tumor.metrics import (
    bootstrap_confidence_intervals,
    compute_metrics,
    plot_confusion_matrix,
    plot_history,
    save_json,
    save_predictions,
)
from brain_tumor.models import (
    MultiScaleViT,
    build_baseline_model,
    configure_vit_trainable_blocks,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate CNN, ViT, or multiscale ViT on the clean MRI split."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "brain_tumor_clean",
    )
    parser.add_argument(
        "--architecture",
        choices=["resnet18", "efficientnet_b0", "vit_b_16", "multiscale_vit"],
        default="resnet18",
    )
    parser.add_argument(
        "--variant",
        choices=["baseline", "no_fusion", "no_rank", "full"],
        default="baseline",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument(
        "--head_lr_multiplier",
        type=float,
        default=10.0,
        help="Learning-rate multiplier for new multiscale fusion and head parameters.",
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--early_stopping_patience", type=int, default=4)
    parser.add_argument("--rank_weight", type=float, default=0.5)
    parser.add_argument("--rank_margin", type=float, default=0.05)
    parser.add_argument("--decoder_channels", type=int, default=128)
    parser.add_argument("--fusion_dropout", type=float, default=0.1)
    parser.add_argument(
        "--trainable_blocks",
        type=int,
        default=2,
        help="Train the last N ViT blocks; use -1 to fine-tune all blocks.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--scratch", action="store_true")
    parser.add_argument(
        "--limit_per_class",
        type=int,
        default=None,
        help="Use a small stratified subset for smoke tests only.",
    )
    parser.add_argument("--bootstrap_samples", type=int, default=500)
    parser.add_argument("--run_root", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_model(args: argparse.Namespace, num_classes: int) -> torch.nn.Module:
    pretrained = not args.scratch
    trainable_blocks = None if args.trainable_blocks == -1 else args.trainable_blocks
    if args.architecture == "multiscale_vit":
        if args.variant == "baseline":
            raise ValueError("multiscale_vit requires --variant no_fusion, no_rank, or full")
        return MultiScaleViT(
            num_classes=num_classes,
            pretrained=pretrained,
            decoder_channels=args.decoder_channels,
            fusion_dropout=args.fusion_dropout,
            use_fusion=args.variant != "no_fusion",
            trainable_blocks=trainable_blocks,
            gradient_checkpointing=args.gradient_checkpointing,
        )

    if args.variant != "baseline":
        raise ValueError("CNN/ViT baselines require --variant baseline")
    model = build_baseline_model(args.architecture, num_classes, pretrained)
    if args.architecture == "vit_b_16":
        configure_vit_trainable_blocks(model, trainable_blocks)
    return model


def prepare_run_dir(args: argparse.Namespace) -> Path:
    name = args.run_name or (
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.architecture}_{args.variant}"
    )
    run_dir = args.run_root.resolve() / name
    if run_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Run directory exists: {run_dir}")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    return run_dir


def parameter_counts(model: torch.nn.Module) -> dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }


def save_history(path: Path, history: list[dict]) -> None:
    if not history:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    args = parse_args()
    if args.image_size != 224 and args.architecture in {"vit_b_16", "multiscale_vit"}:
        raise ValueError("Torchvision ViT-B/16 experiments use --image_size 224")
    if args.accumulation_steps < 1:
        raise ValueError("accumulation_steps must be positive")
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    run_dir = prepare_run_dir(args)
    config = vars(args).copy()
    config.update(
        {
            "data_dir": str(args.data_dir.resolve()),
            "run_root": str(args.run_root.resolve()),
            "run_dir": str(run_dir),
            "device": str(device),
        }
    )
    save_json(run_dir / "config.json", config)

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    save_json(run_dir / "environment.json", environment)

    data = build_dataloaders(
        data_dir=args.data_dir.resolve(),
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        device=device,
        limit_per_class=args.limit_per_class,
    )
    model = build_model(args, len(data.class_names)).to(device)
    counts = parameter_counts(model)
    config["class_names"] = data.class_names
    config["split_sizes"] = {
        "train": len(data.train.dataset),
        "val": len(data.val.dataset),
        "test": len(data.test.dataset),
    }
    config["parameters"] = counts
    save_json(run_dir / "config.json", config)

    if args.architecture == "multiscale_vit":
        backbone_parameters = [
            parameter
            for name, parameter in model.named_parameters()
            if name.startswith("backbone.") and parameter.requires_grad
        ]
        task_parameters = [
            parameter
            for name, parameter in model.named_parameters()
            if not name.startswith("backbone.") and parameter.requires_grad
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_parameters, "lr": args.learning_rate},
                {
                    "params": task_parameters,
                    "lr": args.learning_rate * args.head_lr_multiplier,
                },
            ],
            weight_decay=args.weight_decay,
        )
        config["optimizer_learning_rates"] = {
            "vit_backbone": args.learning_rate,
            "fusion_and_heads": args.learning_rate * args.head_lr_multiplier,
        }
    else:
        trainable_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        config["optimizer_learning_rates"] = {"all_trainable": args.learning_rate}

    def cosine_factor(epoch: int) -> float:
        progress = min(epoch, args.epochs) / max(args.epochs, 1)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cosine_factor)
    save_json(run_dir / "config.json", config)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    effective_rank_weight = (
        args.rank_weight
        if args.architecture == "multiscale_vit" and args.variant != "no_rank"
        else 0.0
    )

    print(json.dumps(environment, ensure_ascii=False))
    print(
        f"Run: {run_dir}\nClasses: {data.class_names}\n"
        f"Split sizes: {config['split_sizes']}\nParameters: {counts}\n"
        f"Effective batch size: {args.batch_size * args.accumulation_steps}"
    )

    history: list[dict] = []
    best_val_f1 = -1.0
    epochs_without_improvement = 0
    start_time = time.perf_counter()
    checkpoint_path = run_dir / "best_checkpoint.pt"

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_output = train_one_epoch(
            model=model,
            loader=data.train,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            accumulation_steps=args.accumulation_steps,
            label_smoothing=args.label_smoothing,
            rank_weight=effective_rank_weight,
            rank_margin=args.rank_margin,
            max_grad_norm=args.max_grad_norm,
        )
        val_output = evaluate(model, data.val, device)
        val_metrics = compute_metrics(
            val_output.labels, val_output.probabilities, data.class_names
        )
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": train_output.loss,
            "train_accuracy": train_output.accuracy,
            "val_loss": val_output.loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_macro_auc_ovr": val_metrics["macro_auc_ovr"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.perf_counter() - epoch_start,
        }
        history.append(row)
        save_history(run_dir / "history.csv", history)
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train loss {row['train_loss']:.4f} acc {row['train_accuracy']:.4f} | "
            f"val loss {row['val_loss']:.4f} acc {row['val_accuracy']:.4f} "
            f"macro-F1 {row['val_macro_f1']:.4f} | {row['epoch_seconds']:.1f}s"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": data.class_names,
                    "config": config,
                    "best_epoch": epoch,
                    "best_val_metrics": val_metrics,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.early_stopping_patience:
                print(f"Early stopping after epoch {epoch}.")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_output = evaluate(model, data.test, device)
    test_metrics = compute_metrics(
        test_output.labels, test_output.probabilities, data.class_names
    )
    test_metrics["confidence_intervals_95"] = bootstrap_confidence_intervals(
        test_output.labels,
        test_output.probabilities,
        data.class_names,
        samples=args.bootstrap_samples,
        seed=args.seed,
    )
    test_metrics["head_accuracies_coarse_to_fine"] = test_output.head_accuracies
    test_metrics["best_epoch"] = checkpoint["best_epoch"]
    test_metrics["best_validation_macro_f1"] = checkpoint["best_val_metrics"][
        "macro_f1"
    ]
    test_metrics["training_seconds"] = time.perf_counter() - start_time
    test_metrics["peak_gpu_memory_bytes"] = (
        int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
    )

    save_json(run_dir / "test_metrics.json", test_metrics)
    save_predictions(
        run_dir / "test_predictions.csv",
        data.split_paths["test"],
        test_output.labels,
        test_output.probabilities,
        data.class_names,
    )
    plot_confusion_matrix(
        run_dir / "confusion_matrix.png",
        np.asarray(test_metrics["confusion_matrix"]),
        data.class_names,
    )
    plot_history(run_dir / "training_curves.png", history)
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False))
    print(f"Completed run: {run_dir}")


if __name__ == "__main__":
    main()
