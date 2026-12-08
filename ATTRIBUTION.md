# 项目与来源

Yuhan Pan（Kelsey-tsrhr）独立开展并维护本项目，研究工作包括模型实现、实验评估、训练优化、结果分析和论文撰写。开发、调试和文档整理使用了 AI 辅助。

项目基于 PyTorch、Torchvision 和相关公开研究。部分历史代码与参考结果来自外部分享；数据集、预训练权重、依赖库和分享材料遵循各自的来源条款。

- 数据集参考：Masoud Nickparvar 的 Brain Tumor MRI Dataset，链接见首页。
- 模型基础：Vision Transformer 与 Torchvision ViT-B/16。
- 实验记录：最新继续训练在 `experiments/continuation_20261207/`；早期对比与消融结果在 `results/clean_split/`。
- 文件校验：`provenance.json` 及补充清单保存来源与归档文件的 SHA-256。
