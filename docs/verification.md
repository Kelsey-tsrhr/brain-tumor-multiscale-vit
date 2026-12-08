# 实验与归档检查

## 历史归档

- 核对 55 条来源文件哈希。
- 检查 Python 与笔记本语法、笔记本输出状态、凭据标记、绝对路径、文件类型及大小。
- 核对五组实验的指标、混淆矩阵和验证集 macro-F1 最佳轮次。
- 模型单元测试覆盖三尺度前向、no-fusion 分支、分类与排序损失及梯度。

运行：

```powershell
python scripts/verify_archive.py
python -m unittest discover -s tests -v
```

模型单元测试需要 PyTorch 等依赖。文件内容变化时，哈希检查会报告对应差异。

## 12 月继续训练实验

```powershell
python experiments/continuation_20261207/verify_run.py
```

打包后已重新加载最终权重，核对 7,200 张图片的文件哈希，并复算所有分类头的验证集与测试集混淆矩阵，结果与归档记录一致。详细检查记录和复评命令见[实验目录](../experiments/continuation_20261207/README.md)。
