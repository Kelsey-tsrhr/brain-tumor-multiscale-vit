# Experiment and Archive Verification

## Historical Archive

- Verify 55 source-file hashes.
- Check Python and notebook syntax, notebook output state, credential markers, absolute paths, file types, and file sizes.
- Check metrics, confusion matrices, and the best validation macro-F1 epoch for five experiments.
- Model unit tests cover three-scale forward passes, the no-fusion branch, classification and ranking losses, and gradients.

Run:

```powershell
python scripts/verify_archive.py
python -m unittest discover -s tests -v
```

Model unit tests require PyTorch and the other dependencies. Hash checks report discrepancies when file contents change.

## Continuation Experiment

```powershell
python experiments/continuation_20261207/verify_run.py
```

After packaging, the final checkpoint was reloaded, all 7,200 image file hashes were checked, and validation and test confusion matrices were recomputed for every classification head. The results matched the archived records. Detailed verification records and re-evaluation commands are available in the [experiment directory](../experiments/continuation_20261207/README.md).
