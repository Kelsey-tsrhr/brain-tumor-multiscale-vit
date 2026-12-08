# Packaging verification — 7 December 2026

The packaged final checkpoint was loaded again using verify_run.py and evaluated on the original local data after packaging:

- All 7,200 image file hashes matched data_manifest.json.
- Source, executed runner, manifest, and final checkpoint hashes matched their recorded identities.
- All four validation confusion matrices matched results.json exactly.
- All four test confusion matrices matched results.json exactly.
- Recomputed accuracy, per-class precision/recall/F1 and macro-F1 matched every saved head result.
- Epoch 6 matched the declared validation-only selection rule across epoch 0 and all six continuation epochs.
- Every tensor in the sanitized initial checkpoint matched the original initial checkpoint exactly; class order matched as well.
- The final checkpoint export was byte-identical; only initial-checkpoint metadata was stripped for distribution.
- The archive's existing 55 provenance records and five earlier experiment summaries passed their existing verification script unchanged.

Verification scope: re-evaluation of the packaged checkpoint on the recorded machine and dataset. The initial and final checkpoints provide explicit starting artifacts for continuation training and inference. Training trajectories depend on the hardware and software environment.
