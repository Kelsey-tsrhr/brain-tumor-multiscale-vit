import os 
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import argparse
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import ViT_B_16_Weights, vit_b_16


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_train_val_indices(samples, val_ratio: float, seed: int):
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")

    grouped = defaultdict(list)
    for idx, (_, class_id) in enumerate(samples):
        grouped[class_id].append(idx)

    rng = random.Random(seed)
    train_indices, val_indices = [], []

    for class_id in sorted(grouped.keys()):
        indices = grouped[class_id]
        rng.shuffle(indices)
        n = len(indices)

        n_val = max(1, int(n * val_ratio))
        n_val = min(n_val, n - 1)
        n_train = n - n_val

        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train : n_train + n_val])

    return train_indices, val_indices


def build_dataloaders(
    data_dir: Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
    val_ratio: float,
    seed: int,
):
    train_dir = data_dir / "Training"
    test_dir = data_dir / "Testing"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Expected Training/ and Testing/ under dataset root: {data_dir}"
        )

    base_dataset = ImageFolder(str(train_dir))
    test_base_dataset = ImageFolder(str(test_dir))
    if base_dataset.class_to_idx != test_base_dataset.class_to_idx:
        raise ValueError("Training and Testing class folders do not match")

    train_idx, val_idx = split_train_val_indices(base_dataset.samples, val_ratio, seed)

    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_dataset = Subset(ImageFolder(str(train_dir), transform=train_transform), train_idx)
    val_dataset = Subset(ImageFolder(str(train_dir), transform=eval_transform), val_idx)
    test_dataset = ImageFolder(str(test_dir), transform=eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader, base_dataset.classes


class ViTFeatureExtractor(nn.Module):
    """Extract a patch feature map from arbitrary ViT-compatible resolutions."""

    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vit = vit_b_16(weights=weights)
        self.embed_dim = self.vit.hidden_dim

    def _interpolate_pos_embedding(self, h: int, w: int) -> torch.Tensor:
        pos = self.vit.encoder.pos_embedding
        cls_pos, patch_pos = pos[:, :1], pos[:, 1:]
        source_side = int(math.sqrt(patch_pos.shape[1]))
        patch_pos = patch_pos.reshape(1, source_side, source_side, self.embed_dim)
        patch_pos = patch_pos.permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(h, w), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.flatten(2).transpose(1, 2)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        x = self.vit.conv_proj(x)
        h, w = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        cls_token = self.vit.class_token.expand(n, -1, -1)
        x = torch.cat([cls_token, x], dim=1)

        # torchvision's encoder assumes a fixed 14x14 position embedding.  Apply
        # the same encoder operations with a position grid interpolated per scale.
        encoder = self.vit.encoder
        x = encoder.dropout(x + self._interpolate_pos_embedding(h, w))
        x = encoder.layers(x)
        x = encoder.ln(x)
        return x[:, 1:].transpose(1, 2).reshape(n, self.embed_dim, h, w)


class ConvFusionBlock(nn.Module):
    """Fuse a ViT skip map with the upsampled coarser representation."""

    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, skip: torch.Tensor, upsampled: torch.Tensor) -> torch.Tensor:
        if upsampled.shape[-2:] != skip.shape[-2:]:
            upsampled = F.interpolate(
                upsampled, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        return self.block(torch.cat([skip, upsampled], dim=1)) + skip


class MultiScaleViTMIMOUNet(nn.Module):
    """image-pyramid encoder and top-down ViT fusion model."""

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        decoder_channels: int = 256,
        fusion_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = ViTFeatureExtractor(pretrained=pretrained)
        d = self.backbone.embed_dim

        self.project_full = nn.Conv2d(d, decoder_channels, 1)
        self.project_half = nn.Conv2d(d, decoder_channels, 1)
        self.project_quarter = nn.Conv2d(d, decoder_channels, 1)
        self.up_quarter_to_half = nn.ConvTranspose2d(
            decoder_channels, decoder_channels, kernel_size=2, stride=2
        )
        self.fuse_half = ConvFusionBlock(decoder_channels, fusion_dropout)
        self.up_half_to_full = nn.ConvTranspose2d(
            decoder_channels, decoder_channels, kernel_size=2, stride=2
        )
        self.fuse_full = ConvFusionBlock(decoder_channels, fusion_dropout)

        self.classifier_quarter = nn.Linear(decoder_channels, num_classes)
        self.classifier_half = nn.Linear(decoder_channels, num_classes)
        self.classifier_full = nn.Linear(decoder_channels, num_classes)

    @staticmethod
    def _classify(feature: torch.Tensor, head: nn.Module) -> torch.Tensor:
        return head(F.adaptive_avg_pool2d(feature, 1).flatten(1))

    def forward(self, x: torch.Tensor):
        x_half = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
        x_quarter = F.interpolate(x, scale_factor=0.25, mode="bilinear", align_corners=False)

        feat_full = self.project_full(self.backbone(x))
        feat_half = self.project_half(self.backbone(x_half))
        feat_quarter = self.project_quarter(self.backbone(x_quarter))

        decoded_half = self.fuse_half(feat_half, self.up_quarter_to_half(feat_quarter))
        decoded_full = self.fuse_full(feat_full, self.up_half_to_full(decoded_half))

        pred_quarter = self._classify(feat_quarter, self.classifier_quarter)
        pred_half = self._classify(decoded_half, self.classifier_half)
        pred_full = self._classify(decoded_full, self.classifier_full)
        return (
            [pred_quarter, pred_half, pred_full],
            [feat_quarter, decoded_half, decoded_full],
            [x_quarter, x_half, x],
        )

    @staticmethod
    def multitask_loss(logits: List[torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
        return torch.stack([F.cross_entropy(logit, targets) for logit in logits]).sum()

    @staticmethod
    def rank_loss(
        logits: List[torch.Tensor],
        targets: torch.Tensor,
        margin: float = 0.05,
    ) -> torch.Tensor:
        probs = [F.softmax(logit, dim=-1) for logit in logits]
        pt = torch.stack([p[torch.arange(targets.size(0), device=targets.device), targets] for p in probs], dim=1)
        loss12 = (pt[:, 0] - pt[:, 1] + margin).clamp(min=0)
        loss23 = (pt[:, 1] - pt[:, 2] + margin).clamp(min=0)
        return (loss12 + loss23).mean()


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_samples = 0
    correct_ens = 0
    correct_quarter = 0
    correct_half = 0
    correct_full = 0
    confusion_matrix = None

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits, _, _ = model(images)

        # Validation/test uses averaged logits from quarter, half and full scales.
        ensemble_logits = (logits[0] + logits[1] + logits[2]) / 3.0
        loss = criterion(ensemble_logits, labels)

        pred_ens = ensemble_logits.argmax(dim=1)
        pred1 = logits[0].argmax(dim=1)
        pred2 = logits[1].argmax(dim=1)
        pred3 = logits[2].argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

        correct_ens += (pred_ens == labels).sum().item()
        correct_quarter += (pred1 == labels).sum().item()
        correct_half += (pred2 == labels).sum().item()
        correct_full += (pred3 == labels).sum().item()

        if confusion_matrix is None:
            num_classes = ensemble_logits.size(1)
            confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.long)

        labels_cpu = labels.detach().cpu()
        pred_ens_cpu = pred_ens.detach().cpu()
        indices = labels_cpu * confusion_matrix.size(0) + pred_ens_cpu
        confusion_matrix += torch.bincount(
            indices,
            minlength=confusion_matrix.numel(),
        ).reshape_as(confusion_matrix)

    return {
        "loss": total_loss / total_samples,
        "acc_ens": correct_ens / total_samples,
        "acc_quarter": correct_quarter / total_samples,
        "acc_half": correct_half / total_samples,
        "acc_full": correct_full / total_samples,
        "confusion_matrix": confusion_matrix,
    }


def format_confusion_matrix(confusion_matrix: torch.Tensor, class_names: List[str]) -> str:
    names = [str(name) for name in class_names]
    row_header = "true\\pred"
    name_width = max(len(row_header), *(len(name) for name in names))
    value_width = max(
        len(str(int(confusion_matrix.max().item()))),
        *(len(name) for name in names),
    )

    header = f"{row_header:>{name_width}}  " + " ".join(f"{name:>{value_width}}" for name in names)
    rows = ["Confusion matrix (rows=true, cols=pred):", header]
    for class_name, row in zip(names, confusion_matrix.tolist()):
        values = " ".join(f"{count:>{value_width}d}" for count in row)
        rows.append(f"{class_name:>{name_width}}  {values}")
    return "\n".join(rows)


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    rank_weight: float,
    rank_margin: float,
):
    model.train()

    total_loss = 0.0
    total_cls_loss = 0.0
    total_rank_loss = 0.0
    total_samples = 0
    total_correct = 0

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits, _, _ = model(images)
        cls_loss = model.multitask_loss(logits, labels)
        rank_loss = model.rank_loss(logits, labels, margin=rank_margin)
        loss = cls_loss + rank_weight * rank_loss

        loss.backward()
        optimizer.step()

        with torch.no_grad():
            ensemble_logits = (logits[0] + logits[1] + logits[2]) / 3.0
            preds = ensemble_logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()

        batch_size = labels.size(0)
        total_samples += batch_size
        total_loss += loss.item() * batch_size
        total_cls_loss += cls_loss.item() * batch_size
        total_rank_loss += rank_loss.item() * batch_size

    return {
        "loss": total_loss / total_samples,
        "cls_loss": total_cls_loss / total_samples,
        "rank_loss": total_rank_loss / total_samples,
        "acc": total_correct / total_samples,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a multi-scale ViT classifier on the brain-tumor dataset"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "data"),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Fraction of Training used for validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank_weight", type=float, default=0.5)
    parser.add_argument("--rank_margin", type=float, default=0.05)
    parser.add_argument("--decoder_channels", type=int, default=256)
    parser.add_argument("--fusion_dropout", type=float, default=0.1)
    parser.add_argument("--save_path", type=str, default="best_vit_ms_brain_tumor.pth")

    parser.add_argument(
        "--scratch",
        action="store_true",
        help="Train ViT from scratch instead of using ImageNet pretrained weights",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    if args.img_size != 224:
        raise ValueError("This implementation currently expects --img_size=224 for vit_b_16.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader, class_names = build_dataloaders(
        data_dir=data_dir,
        image_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    print(f"Classes ({len(class_names)}): {class_names}")
    print(
        "Split sizes - "
        f"train: {len(train_loader.dataset)}, "
        f"val: {len(val_loader.dataset)}, "
        f"test: {len(test_loader.dataset)}"
    )

    model = MultiScaleViTMIMOUNet(
        num_classes=len(class_names),
        pretrained=not args.scratch,
        decoder_channels=args.decoder_channels,
        fusion_dropout=args.fusion_dropout,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    save_path = Path(args.save_path)

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            rank_weight=args.rank_weight,
            rank_margin=args.rank_margin,
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"train_loss: {train_metrics['loss']:.4f}, "
            f"train_cls: {train_metrics['cls_loss']:.4f}, "
            f"train_rank: {train_metrics['rank_loss']:.4f}, "
            f"train_acc: {train_metrics['acc']:.4f}, "
            f"val_loss: {val_metrics['loss']:.4f}, "
            f"val_acc_ens: {val_metrics['acc_ens']:.4f}"
        )

        if val_metrics["acc_ens"] > best_val_acc:
            best_val_acc = val_metrics["acc_ens"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "args": vars(args),
                    "best_val_acc": best_val_acc,
                },
                save_path,
            )
            print(f"Saved best model to {save_path} (val_acc_ens={best_val_acc:.4f})")

    if save_path.exists():
        checkpoint = torch.load(save_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded best model from {save_path} for final test.")

    test_metrics = evaluate(model, test_loader, criterion, device)
    print(
        f"Test loss: {test_metrics['loss']:.4f}, "
        f"test_acc_ens: {test_metrics['acc_ens']:.4f}, "
        f"test_acc_quarter: {test_metrics['acc_quarter']:.4f}, "
        f"test_acc_half: {test_metrics['acc_half']:.4f}, "
        f"test_acc_full: {test_metrics['acc_full']:.4f}"
    )
    print(format_confusion_matrix(test_metrics["confusion_matrix"], class_names))


if __name__ == "__main__":
    main()
