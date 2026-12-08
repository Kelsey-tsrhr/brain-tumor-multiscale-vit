# 多尺度 ViT 网络结构与代码对应

这里区分原始训练脚本 `MultiScaleViTMIMOUNet` 和早期扩展实现 `MultiScaleViT`。各实现的参数如下表。

## 共同的前向流程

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

共享的含义是三个尺度调用同一套 ViT 权重，而不是训练三个独立 ViT。每次调用依然有自己的计算开销。

ViT 的 patch projection 是核和步长均为 16 的卷积；56 不能被 16 整除，输出是 3×3 网格，边缘部分不会被完整 patch 覆盖。位置编码的二维网格用 bicubic 插值适配各尺度，保留 class token；编码完成后取 patch tokens 并恢复为空间特征图。分类头用全局平均池化和线性层输出四个 logits。类别索引应以数据加载器实际记录的类别顺序为准。

## 两套实现的区别

| 项目 | 原始训练脚本 | 扩展实现 |
| --- | --- | --- |
| 文件 | [`train_test_brain_cancer_multiscale.py`](../training_scripts/train_test_brain_cancer_multiscale.py) | [`models.py`](../exploratory/src/brain_tumor/models.py) |
| 类名 | `MultiScaleViTMIMOUNet` | `MultiScaleViT` |
| 投影后通道默认值 | 256 | 128 |
| 向上融合 | 转置卷积上采样；必要时 bilinear 对齐 | 直接 bilinear 对齐 |
| 归一化 | BatchNorm | GroupNorm |
| 融合 | 拼接、两层 3×3 卷积及激活等，再加 skip 残差 | 同类残差结构，具体模块不同 |
| 三头 CE | 求和 | 平均，支持 label smoothing |
| 主干微调 | 不显式冻结 | 默认最后 2 个 block 等可训练 |
| 消融入口 | 完整多尺度模型 | `use_fusion`、训练时 rank 权重等 |

在原始训练脚本中，forward 返回三个头的输出，评估函数再取均值；扩展模型直接在输出字典中提供均值 `logits`。平均 logits 不等同于平均 softmax 概率。

## 排序损失

令三个头对真实标签的 softmax 概率为 p1、p2、p3，margin 为 m：

```text
L_rank = mean(relu(p1 - p2 + m) + relu(p2 - p3 + m))
L = L_classification + rank_weight * L_rank
```

该损失鼓励相邻细尺度头对真实类别的概率比粗尺度头高出 margin。各头的准确率由评估程序分别计算。

## 训练与结果应看哪里

实际运行参数见各 run 的 `config.json`，数据划分和 checkpoint 选择规则见[实验设置](protocols.md)。12 月继续训练以最终融合头作为主输出，同时记录各头及三头均值的结果；详见[最新实验](../experiments/continuation_20261207/README.md)。
