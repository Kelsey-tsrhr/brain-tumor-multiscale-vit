# Extended Experimental Framework

This directory preserves the Python implementation from the earlier `course2_project`. It is a separate implementation from `../training_scripts/` and provides entry points for data preparation, training, ablation studies, and visualization.

Install `exploratory/requirements.txt` from the repository root, then run the following from this directory:

```powershell
python scripts/prepare_data.py --zip_path "YOUR_DATASET.zip" --output_dir data/brain_tumor_clean --seed 42
python train_experiment.py --architecture multiscale_vit --variant full --epochs 6 --batch_size 64 --learning_rate 0.00005 --head_lr_multiplier 10 --trainable_blocks 2 --early_stopping_patience 3 --bootstrap_samples 500 --run_root runs_reproduced --run_name proposed_multiscale_vit --num_workers 0
```

On Windows, `--num_workers 0` simplifies multiprocessing troubleshooting; the archived runs used 4 workers. To run all experiments, use `./run_experiments.ps1 -Python python -NumWorkers 0`. The `--overwrite` option deletes the entire target run or dataset directory; back it up before using this option.

Generate a summary from the archive without MRI data, checkpoints, or training:

```powershell
python scripts/summarize_experiments.py --runs_root ../results/clean_split/runs --output_dir artifacts/archive_summary
```

After retraining, run:

```powershell
python scripts/summarize_experiments.py --runs_root runs_reproduced --output_dir artifacts/new_summary
python scripts/analyze_full_model.py --run_dir runs_reproduced/proposed_multiscale_vit --data_dir data/brain_tumor_clean --num_workers 0
```

Analysis requires the `best_checkpoint.pt` and `test_predictions.csv` files from your training run. Load only trusted local checkpoints: the analysis script uses `torch.load(..., weights_only=False)`.

Archived hyperparameters are stored in `../results/clean_split/runs/*/config.json`; pass the corresponding arguments on the command line for new training runs. Different dataset versions can change the deduplication counts and resulting splits.
