from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    ViT_B_16_Weights,
    efficientnet_b0,
    resnet18,
    vit_b_16,
)


def build_baseline_model(name: str, num_classes: int, pretrained: bool) -> nn.Module:
    if name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if name == "efficientnet_b0":
        model = efficientnet_b0(
            weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        )
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    if name == "vit_b_16":
        model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model
    raise ValueError(f"Unsupported baseline model: {name}")


def configure_vit_trainable_blocks(model: nn.Module, trainable_blocks: int | None) -> None:
    if trainable_blocks is None:
        return
    layers = list(model.encoder.layers.children())
    if not 0 <= trainable_blocks <= len(layers):
        raise ValueError(f"trainable_blocks must be between 0 and {len(layers)}")
    for parameter in model.parameters():
        parameter.requires_grad = False
    for layer in layers[len(layers) - trainable_blocks :]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    for parameter in model.encoder.ln.parameters():
        parameter.requires_grad = True
    for parameter in model.heads.parameters():
        parameter.requires_grad = True


class ViTFeatureExtractor(nn.Module):
    def __init__(
        self,
        pretrained: bool,
        trainable_blocks: int | None,
        gradient_checkpointing: bool,
    ) -> None:
        super().__init__()
        self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        self.embed_dim = self.vit.hidden_dim
        self.gradient_checkpointing = gradient_checkpointing
        configure_vit_trainable_blocks(self.vit, trainable_blocks)

    def _interpolate_position_embedding(self, height: int, width: int) -> torch.Tensor:
        position = self.vit.encoder.pos_embedding
        cls_position, patch_position = position[:, :1], position[:, 1:]
        source_side = int(math.sqrt(patch_position.shape[1]))
        patch_position = patch_position.reshape(
            1, source_side, source_side, self.embed_dim
        ).permute(0, 3, 1, 2)
        patch_position = F.interpolate(
            patch_position,
            size=(height, width),
            mode="bicubic",
            align_corners=False,
        )
        patch_position = patch_position.flatten(2).transpose(1, 2)
        return torch.cat([cls_position, patch_position], dim=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        batch_size = image.shape[0]
        tokens = self.vit.conv_proj(image)
        height, width = tokens.shape[-2:]
        tokens = tokens.flatten(2).transpose(1, 2)
        cls_token = self.vit.class_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls_token, tokens], dim=1)

        encoder = self.vit.encoder
        tokens = encoder.dropout(
            tokens + self._interpolate_position_embedding(height, width)
        )
        for layer in encoder.layers:
            if self.gradient_checkpointing and self.training and any(
                parameter.requires_grad for parameter in layer.parameters()
            ):
                tokens = checkpoint(layer, tokens, use_reentrant=False)
            else:
                tokens = layer(tokens)
        tokens = encoder.ln(tokens)
        return tokens[:, 1:].transpose(1, 2).reshape(
            batch_size, self.embed_dim, height, width
        )


class FusionBlock(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        groups = min(8, channels)
        while channels % groups != 0:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
        )

    def forward(self, skip: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        coarse = F.interpolate(
            coarse, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.block(torch.cat([skip, coarse], dim=1)) + skip


class MultiScaleViT(nn.Module):
    """Shared ViT encoder, top-down multiscale fusion, and progressive heads."""

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        decoder_channels: int = 128,
        fusion_dropout: float = 0.1,
        use_fusion: bool = True,
        trainable_blocks: int | None = 2,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.use_fusion = use_fusion
        self.backbone = ViTFeatureExtractor(
            pretrained=pretrained,
            trainable_blocks=trainable_blocks,
            gradient_checkpointing=gradient_checkpointing,
        )
        hidden = self.backbone.embed_dim
        self.project_full = nn.Conv2d(hidden, decoder_channels, kernel_size=1)
        self.project_half = nn.Conv2d(hidden, decoder_channels, kernel_size=1)
        self.project_quarter = nn.Conv2d(hidden, decoder_channels, kernel_size=1)
        self.fuse_half = FusionBlock(decoder_channels, fusion_dropout)
        self.fuse_full = FusionBlock(decoder_channels, fusion_dropout)
        self.head_quarter = nn.Linear(decoder_channels, num_classes)
        self.head_half = nn.Linear(decoder_channels, num_classes)
        self.head_full = nn.Linear(decoder_channels, num_classes)

    @staticmethod
    def _classify(feature: torch.Tensor, head: nn.Module) -> torch.Tensor:
        return head(F.adaptive_avg_pool2d(feature, 1).flatten(1))

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        half = F.interpolate(
            image, scale_factor=0.5, mode="bilinear", align_corners=False
        )
        quarter = F.interpolate(
            image, scale_factor=0.25, mode="bilinear", align_corners=False
        )
        feature_full = self.project_full(self.backbone(image))
        feature_half = self.project_half(self.backbone(half))
        feature_quarter = self.project_quarter(self.backbone(quarter))

        if self.use_fusion:
            diagnostic_half = self.fuse_half(feature_half, feature_quarter)
            diagnostic_full = self.fuse_full(feature_full, diagnostic_half)
        else:
            diagnostic_half = feature_half
            diagnostic_full = feature_full

        head_logits = [
            self._classify(feature_quarter, self.head_quarter),
            self._classify(diagnostic_half, self.head_half),
            self._classify(diagnostic_full, self.head_full),
        ]
        ensemble_logits = torch.stack(head_logits, dim=0).mean(dim=0)
        return {
            "logits": ensemble_logits,
            "head_logits": head_logits,
            "features": [feature_quarter, diagnostic_half, diagnostic_full],
        }


def progressive_rank_loss(
    head_logits: list[torch.Tensor], labels: torch.Tensor, margin: float
) -> torch.Tensor:
    probabilities = [F.softmax(logits, dim=1) for logits in head_logits]
    batch_indices = torch.arange(labels.shape[0], device=labels.device)
    correct_probabilities = torch.stack(
        [probability[batch_indices, labels] for probability in probabilities], dim=1
    )
    coarse_to_middle = F.relu(
        correct_probabilities[:, 0] - correct_probabilities[:, 1] + margin
    )
    middle_to_fine = F.relu(
        correct_probabilities[:, 1] - correct_probabilities[:, 2] + margin
    )
    return (coarse_to_middle + middle_to_fine).mean()
