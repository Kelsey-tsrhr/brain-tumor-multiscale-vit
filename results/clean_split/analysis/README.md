# Extended-Experiment Visualizations

- `class_distribution.png`: class and split distributions after pixel deduplication. In the figure, “leakage-free” refers to exact-pixel deduplication; patient-level independence has not been verified.
- `progressive_heads.png`: performance of the classification heads at each scale in the extended full model.
- `tsne_features.png`: a t-SNE projection of features from the extended model.

These figures correspond to the local pixel-deduplicated experiment. Classification metrics are stored in each run's `test_metrics.json`.

Recomputing the analysis requires local data, model checkpoints, and per-image predictions. Entry points: [analyze_full_model.py](../../../exploratory/scripts/analyze_full_model.py) and [visualize_dataset.py](../../../exploratory/scripts/visualize_dataset.py).
