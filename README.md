# Multi-Scale ViT for Brain Tumor MRI Classification

Brain Tumor MRI Classification with PyTorch and Torchvision

This research and learning project focuses on four-class brain tumor MRI classification: `glioma`, `meningioma`, `notumor`, and `pituitary`. It covers CNN/ViT baselines, multi-scale feature extraction with a shared ViT, cross-scale feature fusion, and progressive classification heads.

This is **Yuhan Pan's independent brain tumor MRI classification research project**. The work spans model implementation, CNN/ViT comparisons and ablation experiments, experimental analysis, and manuscript preparation. Project and technical sources are documented in [ATTRIBUTION.md](ATTRIBUTION.md).

## Latest Results and Reproduction

The final fusion head achieved **99.20% validation accuracy, 95.19% test accuracy, and 95.09% test macro-F1**. Configurations, complete epoch logs, code, environment details, dataset split/hash manifests, and model re-evaluation tools are archived. Initial and final checkpoints are provided separately as release assets.

**[Experiment Configuration, Results, and Reproduction](experiments/continuation_20261207/README.md)** · **[Model Checkpoints](https://github.com/Kelsey-tsrhr/brain-tumor-multiscale-vit/releases/tag/continuation-20261207)**

These results use the final fusion head on the original image-level split. Averaging the three heads of the same checkpoint gives 94.31% test accuracy. See the [experiment documentation](experiments/continuation_20261207/README.md) for the split, duplicate-image audit, and training settings.

The associated paper, *Multi-Scale Progressive Fusion Network for Brain Tumor MRI Classification*, has been accepted at DCSSE 2026.

See the [project guide](docs/archive_inventory.md) for directory and experiment entry points.

## Repository Contents

| Path | Contents |
| --- | --- |
| [`training_scripts/`](training_scripts/) | Training entry points for baseline and multi-scale models |
| [`exploratory/`](exploratory/) | Earlier extended framework: pixel deduplication, dataset repartitioning, training, ablations, metrics, and visualization |
| [`results/clean_split/`](results/clean_split/) | Archived extended-framework results, per-run configurations, metrics, training curves, and confusion matrices |
| [`results/original_runs/`](results/original_runs/) | Seed-43 training logs for epochs 1–15 of 20 |
| [`tools/`](tools/) | Utilities for repeated experiments with a fixed data split |
| [`docs/protocols.md`](docs/protocols.md) | Mapping between data splits, training settings, and results |
| [`provenance.json`](provenance.json) | SHA-256 checksums for copied code and records |
| [`notebooks/mnist/`](notebooks/mnist/) | Introductory Torchvision ViT + MNIST notebooks, including a code-only version and random prediction examples |
| [`docs/network_structure.md`](docs/network_structure.md) | Architecture descriptions and differences between the two multi-scale ViT implementations |
| [`literature/`](literature/) | Literature links and archived summary notes |
| [`results/clean_split/analysis/`](results/clean_split/analysis/) | Archived per-head results, t-SNE plots, and class-distribution charts |
| [`provenance_supplement_20261201.json`](provenance_supplement_20261201.json) | Source hashes for supplementary files and notebook-cleaning notes |

Files tracked in Git exclude manuscript drafts, raw MRI images, dataset archives, training weights, per-image predictions, Word/PDF manuscript revisions, tracked changes and comments, acceptance letters, registration forms, payment information, and similarity-check reports. Checkpoints are stored separately as release assets. Do not commit the entire local working directory to this repository.

## Two Implementations and Their Default Settings

Both implementations use inputs at 56×56, 112×112, and 224×224 pixels with a shared ViT-B/16 encoder, but their architectures and training protocols differ.

| Setting | Current Defaults of the Original Multi-Scale Script | Archived Full-Model Configuration of the Extended Framework |
| --- | --- | --- |
| Data split | Keep the original Testing set; reserve 20% of Training for validation | Global pixel deduplication followed by a stratified 70%/15%/15% split |
| Fusion channels | 256 | 128 |
| Upsampling and normalization | Transposed convolution, bilinear alignment when needed; BatchNorm | Bilinear interpolation; GroupNorm |
| Backbone updates | Unfrozen backbone; all model parameters passed to the optimizer | Only the last 2 ViT blocks, final normalization, and related parameters are trainable |
| Classification loss | Sum of cross-entropy losses from three heads | Mean of label-smoothed cross-entropy losses from three heads |
| Epochs / batch size | 20 / 32 | 6 / 64 |
| Learning rate | Uniform 5e-5 | Backbone 5e-5; new modules 5e-4 |
| Weight decay | 5e-4 | 1e-4 |
| Best checkpoint | Validation ensemble accuracy | Validation macro-F1 |

External reference results: **98.84% validation / 95.00% test accuracy**. Local runs are recorded separately under their respective data splits.

## Archived Extended-Framework Results

Source: [`experiment_comparison.csv`](results/clean_split/experiment_comparison.csv).

| Model | Test accuracy | Macro-F1 | Macro-AUC |
| --- | ---: | ---: | ---: |
| ResNet-18 | 97.40% | 97.40% | 99.70% |
| ViT-B/16 | 94.89% | 94.92% | 99.36% |
| Multi-scale, no fusion | 93.73% | 93.77% | 99.05% |
| Multi-scale, no rank loss | 93.44% | 93.48% | 99.06% |
| Full multi-scale model | 93.15% | 93.18% | 99.02% |

ResNet-18 achieved the highest test accuracy in this experiment. See each run's configuration for its training duration and trainable parameters.

Local data audit: 7,200 source images and 6,878 pixel-unique images. Removing 322 duplicate copies produced a split of 4,812 / 1,029 / 1,037 images. Evaluation is image-level; see the [experimental protocols](docs/protocols.md) for pixel-deduplication rules and patient-information availability.

## Environment and Quick Start

The recorded environment used Python 3.13.5, PyTorch 2.6.0+cu124, Torchvision 0.21.0+cu124, and an RTX 4060 Laptop GPU. Use an isolated Python environment and follow the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/) for your system. Full training, particularly full-backbone ViT fine-tuning, can require substantial GPU memory.

```powershell
python -m pip install -r exploratory/requirements.txt
```

After installing dependencies, run the archive checks and synthetic-input tests:

```powershell
python scripts/verify_archive.py
python -m unittest discover -s tests -v
```

### Option A: Original Training Scripts

Obtain and extract the dataset separately under its source terms. Use the following directory structure:

```text
data/brain_tumor/
  Training/{glioma,meningioma,notumor,pituitary}/
  Testing/{glioma,meningioma,notumor,pituitary}/
```

```powershell
python training_scripts/train_test_brain_cancer_multiscale.py --data_dir data/brain_tumor --num_workers 0
python training_scripts/train_test_brain_cancer.py --data_dir data/brain_tumor --backbone vit_b_16 --num_workers 0
```

**Check the original script settings before running:** the multi-scale script hardcodes `CUDA_VISIBLE_DEVICES="0"`, while the baseline script hardcodes `"1"` and may fall back to CPU on a single-GPU system. The baseline's `--scratch` flag uses `store_true` with a default of `True`, so its original CLI always trains from random initialization and provides no inverse flag to enable pretrained weights. The multi-scale script uses ImageNet pretraining by default. CUDA environment variables set externally are overridden by the scripts.

Record any changes to GPU selection, initialization, or batch size in the run configuration. Create the parent directory before specifying `--save_path`, and save checkpoints under separate filenames.

### Option B: Extended Framework

```powershell
cd exploratory
python scripts/prepare_data.py --zip_path "YOUR_DATASET.zip" --output_dir data/brain_tumor_clean --seed 42
python train_experiment.py --architecture resnet18 --variant baseline --scratch --epochs 1 --batch_size 8 --num_workers 0 --limit_per_class 8 --bootstrap_samples 10 --run_name smoke_check
```

The commands above perform a pipeline smoke test. To run the five experiments with the archived hyperparameters:

```powershell
.\run_experiments.ps1
```

This downloads the required pretrained weights and runs training. By default, it stops if an output with the same name already exists rather than overwriting it. To summarize existing archived results without training:

```powershell
python scripts/summarize_experiments.py --runs_root ../results/clean_split/runs --output_dir artifacts/archive_summary
```

See [`exploratory/README.md`](exploratory/README.md) for details.

## Sources and Usage

- Dataset: [Brain Tumor MRI Dataset — Masoud Nickparvar](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). Obtain the data separately and follow its terms; verify the file version against the dataset manifest when reproducing results.
- Models: [Vision Transformer](https://arxiv.org/abs/2010.11929) and [Torchvision](https://docs.pytorch.org/vision/stable/models.html).
- Project and technical sources: [`ATTRIBUTION.md`](ATTRIBUTION.md).
