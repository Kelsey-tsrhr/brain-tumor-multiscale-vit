# Multi-scale ViT: Results and Reproduction

The **final fine-scale fusion head** achieved **99.20% validation accuracy, 95.19% test accuracy, and 95.09% test macro-F1** on the original image-level split. This research archive by Yuhan Pan includes the executed source, configuration, complete epoch records, data fingerprints, metrics, and model checkpoints. The training procedure and evaluation rules are documented below.

## Results and selection

The final fusion head was selected as the primary output before the six-epoch continuation run.

| Output of the same selected checkpoint | Validation (1,120 images) | Test (1,600 images) |
| --- | ---: | ---: |
| Final fusion head (primary) | 99.1964% (1,111 correct) | 95.1875% (1,523 correct) |
| Mean logits of all three heads | 99.0179% | 94.3125% |

Primary test macro-F1: **95.0850%**. Best epoch: **6**. Selection used maximum validation final-head accuracy, with lower validation cross-entropy as the tie-breaker. Epoch 0 was also a candidate. The selected checkpoint was evaluated on the test set after the fixed six epochs. All head results and per-class measures are retained in results.json. Glioma recall is 83.25%; the other three class recalls are 98.25%, 99.75%, and 99.50%.

The starting checkpoint's final-head test accuracy was 94.9375%. Under the same output rule, continuation increased accuracy by **0.25 percentage points (four images)**. The pixel-deduplicated CNN/ViT experiments use a separate split and are reported separately. The numerical reference of 98.84% validation / 95.00% test is exceeded here, but the original mean-head inference rule is different.

## Saved files

- model_definition.py: byte-identical network/dataloader source used in this run.
- controlled_continuation.py: byte-identical executed continuation runner; hashes match config.json.
- config.json, history.json, training_log.txt, results.json: original run records, including epoch 0 and every additional epoch.
- data_manifest.json: relative image paths, exact file hashes, RGB pixel hashes, labels, and train/validation/test membership.
- data_audit.json: split sizes and exact-pixel overlap audit.
- environment.json: observed environment; artifact_manifest.json: checkpoint hashes and export provenance.
- verify_run.py: offline arithmetic checks, dataset hash checks, and optional checkpoint re-evaluation.
- predict_selected.py: final-head single-image inference, CPU or CUDA.

Weights are stored as GitHub Release assets. The initial export removes machine-local metadata but preserves every tensor exactly; its new file hash is documented. The final checkpoint is byte-identical to the selected checkpoint. Download both from the continuation-20261207 release of this repository. Access follows repository visibility.

## Environment

Recorded: Windows, Python 3.13.5, PyTorch 2.6.0+cu124, Torchvision 0.21.0+cu124, NumPy 2.4.4, Pillow 11.3.0; NVIDIA RTX 4060 Laptop GPU (8 GB), CUDA build 12.4, cuDNN 90100.

From the repository root, in a fresh Python environment:

    python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
    python -m pip install numpy==2.4.4 pillow==11.3.0
    gh release download continuation-20261207 --repo Kelsey-tsrhr/brain-tumor-multiscale-vit --dir checkpoints --pattern "*.pth"
    python experiments/continuation_20261207/verify_run.py

Recorded runtime: Windows and the versions above. Training requires CUDA BF16 support; inference supports CPU. The archived model source selects GPU 0. Strict deterministic algorithms are disabled, so training trajectories can vary across hardware and software versions. Installation in a fresh environment is a separate setup check.

## Data identity and evaluation

Provide a local dataset root with Training and Testing directories, each containing glioma, meningioma, notumor, and pituitary. The archived local collection has 5,600 Training images and 1,600 Testing images. A stratified seed-42 split divides Training into 4,480 training and 1,120 validation images. Obtain images separately and use the manifest to confirm the exact 7,200-file dataset version.

Replace DATA_ROOT with the local dataset path:

    python experiments/continuation_20261207/verify_run.py --data DATA_ROOT --checkpoint checkpoints/best_model.pth --device cuda
    python experiments/continuation_20261207/predict_selected.py IMAGE_PATH --checkpoint checkpoints/best_model.pth --device cpu

The evaluation command checks file hashes and checkpoint identity before recomputing all four validation and test confusion matrices. Exact matches are expected in the recorded environment. A failed hash check identifies a dataset-version mismatch.

## Repeat the six-epoch continuation

    python experiments/continuation_20261207/controlled_continuation.py --source experiments/continuation_20261207/model_definition.py --checkpoint checkpoints/initial_model.pth --data DATA_ROOT --audit-manifest experiments/continuation_20261207/data_manifest.json --out artifacts/continuation_repeat

Use a new output directory. The runner verifies image hashes and split membership and asserts the expected initial validation accuracies. The sanitized initial checkpoint has identical tensors but a different serialized-file hash; a repeat's configuration will correctly record that new hash. Each repeat saves a separate run record.

Parameters: all backbone parameters trainable; AdamW with backbone LR 3e-6, new-module LR 1e-5, weight decay 5e-4; cosine decay over 6 epochs to zero; batch 32; training seed 20261207; split seed 42; workers 0; 256 fusion channels; dropout 0.1. Loss is the sum of three cross-entropies plus 0.1 times the ranking loss (margin 0.05). Training uses BF16 autocast and evaluation FP32. Augmentation is resize to 224, horizontal flipping, rotations up to 10 degrees, brightness/contrast jitter 0.15, and ImageNet normalization. Validation/test use deterministic resize and normalization. Label smoothing and gradient clipping are disabled.

Reproduction starts from the supplied trained checkpoint and resets the optimizer. The recipe covers the six-epoch continuation. Initial checkpoint arguments are saved in artifact_manifest.json; the original optimizer state and full initial-training history are unavailable.

## Evaluation scope

The original split is retained for benchmark comparison. The RGB pixel audit finds 6,878 unique images in 7,200 files: 60 validation images and 88 test images match training images; 29 test images match validation images. These overlap counts intersect. Patient identifiers are unavailable, and the audit checks exact pixel duplicates.

This is a **single exploratory image-level run on previously inspected test data**. The reported performance applies to that protocol, including its cross-split duplicates. The pixel-deduplicated baseline/ablation study has its own split and results.

Project and third-party sources are listed in [ATTRIBUTION.md](../../ATTRIBUTION.md).
