from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import progressive_rank_loss


@dataclass
class EpochOutput:
    loss: float
    accuracy: float
    labels: np.ndarray | None = None
    probabilities: np.ndarray | None = None
    head_accuracies: list[float] | None = None


def _model_output(model: nn.Module, images: torch.Tensor) -> dict:
    output = model(images)
    if isinstance(output, torch.Tensor):
        return {"logits": output, "head_logits": [output]}
    return output


def _loss(
    output: dict,
    labels: torch.Tensor,
    label_smoothing: float,
    rank_weight: float,
    rank_margin: float,
) -> torch.Tensor:
    head_logits = output["head_logits"]
    classification = torch.stack(
        [
            F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
            for logits in head_logits
        ]
    ).mean()
    if len(head_logits) < 3 or rank_weight == 0:
        return classification
    return classification + rank_weight * progressive_rank_loss(
        head_logits, labels, margin=rank_margin
    )


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    accumulation_steps: int,
    label_smoothing: float,
    rank_weight: float,
    rank_margin: float,
    max_grad_norm: float,
) -> EpochOutput:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    use_amp = device.type == "cuda"

    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            output = _model_output(model, images)
            loss = _loss(
                output,
                labels,
                label_smoothing,
                rank_weight,
                rank_margin,
            )
        scaler.scale(loss / accumulation_steps).backward()
        should_step = step % accumulation_steps == 0 or step == len(loader)
        if should_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        batch_size = labels.shape[0]
        total_samples += batch_size
        total_loss += float(loss.detach()) * batch_size
        total_correct += int((output["logits"].argmax(dim=1) == labels).sum())

    return EpochOutput(
        loss=total_loss / total_samples,
        accuracy=total_correct / total_samples,
    )


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
) -> EpochOutput:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    labels_all: list[torch.Tensor] = []
    probabilities_all: list[torch.Tensor] = []
    head_correct: list[int] | None = None
    use_amp = device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            output = _model_output(model, images)
            logits = output["logits"]
            loss = F.cross_entropy(logits, labels)
        probabilities = F.softmax(logits.float(), dim=1)
        batch_size = labels.shape[0]
        total_samples += batch_size
        total_loss += float(loss) * batch_size
        total_correct += int((logits.argmax(dim=1) == labels).sum())
        labels_all.append(labels.cpu())
        probabilities_all.append(probabilities.cpu())
        if head_correct is None:
            head_correct = [0] * len(output["head_logits"])
        for index, head_logits in enumerate(output["head_logits"]):
            head_correct[index] += int((head_logits.argmax(dim=1) == labels).sum())

    return EpochOutput(
        loss=total_loss / total_samples,
        accuracy=total_correct / total_samples,
        labels=torch.cat(labels_all).numpy(),
        probabilities=torch.cat(probabilities_all).numpy(),
        head_accuracies=[value / total_samples for value in (head_correct or [])],
    )
