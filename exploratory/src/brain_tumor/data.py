from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class DataBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    class_names: list[str]
    split_paths: dict[str, list[str]]


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _stratified_subset(dataset: ImageFolder, per_class: int, seed: int) -> Subset:
    grouped: dict[int, list[int]] = {}
    for index, (_, class_id) in enumerate(dataset.samples):
        grouped.setdefault(class_id, []).append(index)
    rng = random.Random(seed)
    selected: list[int] = []
    for class_id in sorted(grouped):
        indices = grouped[class_id]
        rng.shuffle(indices)
        selected.extend(indices[: min(per_class, len(indices))])
    selected.sort()
    return Subset(dataset, selected)


def _paths_for_dataset(dataset: ImageFolder | Subset) -> list[str]:
    if isinstance(dataset, Subset):
        base = dataset.dataset
        return [str(Path(base.samples[index][0]).resolve()) for index in dataset.indices]
    return [str(Path(path).resolve()) for path, _ in dataset.samples]


def build_dataloaders(
    data_dir: Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
    limit_per_class: int | None = None,
) -> DataBundle:
    split_dirs = {name: data_dir / name for name in ("train", "val", "test")}
    missing = [str(path) for path in split_dirs.values() if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Prepared split directories are missing: {missing}")

    train_transform: Callable = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_transform: Callable = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    datasets: dict[str, ImageFolder | Subset] = {
        "train": ImageFolder(str(split_dirs["train"]), transform=train_transform),
        "val": ImageFolder(str(split_dirs["val"]), transform=eval_transform),
        "test": ImageFolder(str(split_dirs["test"]), transform=eval_transform),
    }
    class_names = list(datasets["train"].dataset.classes) if isinstance(
        datasets["train"], Subset
    ) else list(datasets["train"].classes)

    for name in ("val", "test"):
        dataset = datasets[name]
        names = dataset.dataset.classes if isinstance(dataset, Subset) else dataset.classes
        if list(names) != class_names:
            raise ValueError(f"Class order differs in {name}: {names} vs {class_names}")

    if limit_per_class is not None:
        if limit_per_class < 1:
            raise ValueError("limit_per_class must be positive")
        datasets = {
            name: _stratified_subset(dataset, limit_per_class, seed + offset)
            for offset, (name, dataset) in enumerate(datasets.items())
        }

    generator = torch.Generator()
    generator.manual_seed(seed)
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": num_workers > 0,
        "worker_init_fn": _seed_worker,
    }
    loaders = {
        "train": DataLoader(
            datasets["train"], shuffle=True, generator=generator, **common
        ),
        "val": DataLoader(datasets["val"], shuffle=False, **common),
        "test": DataLoader(datasets["test"], shuffle=False, **common),
    }
    return DataBundle(
        train=loaders["train"],
        val=loaders["val"],
        test=loaders["test"],
        class_names=class_names,
        split_paths={name: _paths_for_dataset(dataset) for name, dataset in datasets.items()},
    )
