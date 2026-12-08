# Multi-Scale ViT Architecture and Code

This document distinguishes the original training-script model, `MultiScaleViTMIMOUNet`, from the earlier extended implementation, `MultiScaleViT`. Their settings are compared below.

## Shared Forward Pipeline

```text
RGB MRI [B,3,224,224]
  ├─ resize 56×56  → shared ViT → [B,768,3,3]   → 1×1 projection → coarse feature
  ├─ resize 112×112 → shared ViT → [B,768,7,7]  → 1×1 projection → middle feature
  └─ input 224×224  → shared ViT → [B,768,14,14] → 1×1 projection → fine feature

coarse feature → head 1
coarse feature ↑ + middle feature → convolutional fusion → head 2
fused middle   ↑ + fine feature   → convolutional fusion → head 3

three heads → mean logits → argmax → one of four classes
```

“Shared” means that all three scales use the same ViT weights rather than three independently trained ViTs. Each encoder call still incurs its own computational cost.

The ViT patch projection is a convolution with kernel size and stride both equal to 16. Since 56 is not divisible by 16, it produces a 3×3 grid, leaving edge pixels outside complete patches. The two-dimensional positional-embedding grid is adapted to each scale using bicubic interpolation, while retaining the class token. After encoding, patch tokens are reshaped into spatial feature maps. Classification heads use global average pooling and a linear layer to produce four logits. Class indices follow the class order recorded by the data loader.

## Differences Between Implementations

| Setting | Original Training Script | Extended Implementation |
| --- | --- | --- |
| File | [`train_test_brain_cancer_multiscale.py`](../training_scripts/train_test_brain_cancer_multiscale.py) | [`models.py`](../exploratory/src/brain_tumor/models.py) |
| Class | `MultiScaleViTMIMOUNet` | `MultiScaleViT` |
| Default projected channels | 256 | 128 |
| Coarse-to-fine upsampling | Transposed convolution; bilinear alignment when needed | Direct bilinear alignment |
| Normalization | BatchNorm | GroupNorm |
| Fusion | Concatenation, two 3×3 convolutions with activations, and a skip residual | A similar residual structure with different module details |
| Three-head CE | Sum | Mean, with label-smoothing support |
| Backbone fine-tuning | No explicit freezing | The last 2 blocks and related layers are trainable by default |
| Ablation controls | Full multi-scale model | `use_fusion`, training-time ranking weight, and related settings |

In the original script, forward returns the outputs of three heads and the evaluation function averages them. The extended model provides the mean directly as `logits` in its output dictionary. Averaging logits is not equivalent to averaging softmax probabilities.

## Ranking Loss

Let p1, p2, and p3 denote the three heads' softmax probabilities for the true label, with margin m:

```text
L_rank = mean(relu(p1 - p2 + m) + relu(p2 - p3 + m))
L = L_classification + rank_weight * L_rank
```

This loss encourages each finer-scale head to assign the true class a probability at least one margin higher than the adjacent coarser head. Each head's accuracy is computed separately during evaluation.

## Training Settings and Results

See each run's `config.json` for executed parameters and the [experimental protocols](protocols.md) for data splits and checkpoint selection. The continuation experiment uses the final fusion head as its primary output and also records individual-head and mean-logit results; see the [latest experiment](../experiments/continuation_20261207/README.md).
