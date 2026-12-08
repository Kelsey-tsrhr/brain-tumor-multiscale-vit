# Introductory Study: Torchvision ViT + MNIST

- `mnist_vit_torchvision.ipynb`: an annotated version with training curves and prediction visualizations; it uses a subset by default for quick runs.
- `mnist_vit_torchvision_simple.ipynb`: a concise, code-only version with a cell that randomly selects a test image and displays its prediction.

Both notebooks use a small Torchvision `VisionTransformer` for an introduction to ten-class MNIST handwritten-digit classification.

In a Python environment compatible with PyTorch/Torchvision, install `jupyterlab matplotlib tqdm`, then run `jupyter lab` from this directory and execute the cells in order. The data cell downloads MNIST from the internet; training takes time and saves local checkpoints. All checkpoints and downloaded data are excluded by `.gitignore`.

The notebooks contain code cells that generate curves and prediction examples when executed. The instructional version displays test accuracy after each epoch; the research experiments use a separate validation set for tuning.
