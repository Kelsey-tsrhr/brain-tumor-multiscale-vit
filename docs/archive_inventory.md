# Project Guide

1. Latest results and reproduction: [Multi-scale ViT results](../experiments/continuation_20261207/README.md).
2. Network architecture: [Models and code](network_structure.md).
3. Original training entry points: [training_scripts](../training_scripts/).
4. Data deduplication, baselines, and ablations: [exploratory](../exploratory/), with results in [results/clean_split](../results/clean_split/).
5. Experimental settings: [protocols.md](protocols.md); verification commands: [verification.md](verification.md).
6. Learning notebooks: [ViT + MNIST](../notebooks/mnist/); literature resources: [literature](../literature/).
7. Project and sources: [ATTRIBUTION.md](../ATTRIBUTION.md).

## Files and Models

The Git repository contains code, documentation, experiment configurations, logs, metrics, and verification manifests. Initial and final checkpoints are available in the [continuation-20261207 Release](https://github.com/Kelsey-tsrhr/brain-tumor-multiscale-vit/releases/tag/continuation-20261207). Obtain MRI images separately as described in the data instructions.

The two provenance manifests in the repository root contain 55 verification records for historical files. The latest experiment has its own data manifest, code hashes, and checkpoint hashes.
