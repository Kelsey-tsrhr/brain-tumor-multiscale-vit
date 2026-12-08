# Experimental Protocols and Results

## 1. Original Training Scripts

Both scripts read Training and Testing directories and create a stratified validation split from Training. The multi-scale model uses three input resolutions, a shared ViT, 256-channel projections, transposed-convolution and BatchNorm fusion, mean logits across three classification heads, summed cross-entropy, and ranking loss.

- The baseline and multi-scale scripts use their respective default initialization, learning rates, weight decay, and data augmentation.
- The baseline selects GPU 1 and random initialization; the multi-scale script selects GPU 0 and ImageNet pretraining by default. Changing the baseline initialization requires adjusting its argument handling.
- All multi-scale model parameters are passed to the optimizer; feature extraction bypasses the original ViT classifier.
- Fusion and ranking-loss ablations use the variant entry points in the extended framework.
- External reference results: 98.84% validation accuracy and 95.00% test accuracy.

## 2. Pixel-Deduplicated Baselines and Ablations

The extended framework globally deduplicates images by decoded RGB pixels, then creates a stratified training/validation/test split of approximately 70%/15%/15%: 4,812 / 1,029 / 1,037 images.

ResNet-18 trains for up to 10 epochs, ViT-B/16 for up to 8, and multi-scale variants for up to 6, with early-stopping patience=3 and seed=42. Per-run settings, best epochs, and metrics are recorded in config.json, history.csv, and test_metrics.json.

Models are selected by validation macro-F1. Evaluation includes accuracy, macro-F1, OVR AUC, confusion matrices, and image-level bootstrap intervals. ResNet-18 achieved the highest test accuracy in this experiment at 97.40%; the full multi-scale model achieved 93.15%. Training duration and trainable parameters differ across configurations.

Deduplication checks for identical RGB pixels. Patient identity and near duplicates have not been verified; “leakage-free” in historical figures refers to this pixel-deduplication step. Analysis requires local data, model checkpoints, and per-image prediction files.

## 3. Continuation Training and Final Fusion Head Results

Starting from a trained seed-42 checkpoint, the optimizer is reset and training continues for six epochs at low learning rates. The original image-level split contains 4,480 / 1,120 / 1,600 images.

The final fusion head is the primary output. Checkpoint selection uses validation accuracy, with validation cross-entropy as the tie-breaker. The best epoch is 6, with 99.1964% validation accuracy and 95.1875% test accuracy. The mean logits of all three heads from the same checkpoint yield 94.3125% test accuracy. Full settings and re-evaluation commands are provided in the [experiment documentation](../experiments/continuation_20261207/README.md).

This single exploratory experiment uses previously inspected test data. The pixel audit found 60 validation images and 88 test images matching training images, plus 29 test images matching validation images. Patient identifiers are unavailable, and evaluation is image-level. Results from the two split protocols are reported separately.

## 4. Historical Repeated-Run Records

results/original_runs/incomplete_seed43.log records epochs 1–15/20 with a 4,480 / 1,120 / 1,600 split and split seed=42. The log ends during training.

## 5. Record Keeping

Each new experiment uses a separate directory for configurations, data manifests, code versions, training histories, and metrics. The provenance manifests record hashes of historical files at archival time; the continuation experiment separately binds the executed code and checkpoint hashes.
