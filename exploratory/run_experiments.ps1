param(
    [string]$Python = "python",
    [string]$RunRoot = "runs_reproduced",
    [int]$NumWorkers = 4
)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    $commonArgs = @(
        "--data_dir", "data/brain_tumor_clean",
        "--num_workers", "$NumWorkers", "--seed", "42",
        "--early_stopping_patience", "3", "--bootstrap_samples", "500",
        "--run_root", $RunRoot
    )
    $experiments = @(
        @{ Architecture="resnet18"; Variant="baseline"; Epochs="10"; LearningRate="0.0001"; Name="baseline_resnet18" },
        @{ Architecture="vit_b_16"; Variant="baseline"; Epochs="8"; LearningRate="0.00005"; Name="baseline_vit_b16" },
        @{ Architecture="multiscale_vit"; Variant="no_fusion"; Epochs="6"; LearningRate="0.00005"; Name="ablation_no_fusion" },
        @{ Architecture="multiscale_vit"; Variant="no_rank"; Epochs="6"; LearningRate="0.00005"; Name="ablation_no_rank" },
        @{ Architecture="multiscale_vit"; Variant="full"; Epochs="6"; LearningRate="0.00005"; Name="proposed_multiscale_vit" }
    )
    foreach ($experiment in $experiments) {
        & $Python train_experiment.py @commonArgs `
            --architecture $experiment.Architecture --variant $experiment.Variant `
            --epochs $experiment.Epochs --learning_rate $experiment.LearningRate `
            --batch_size 64 --head_lr_multiplier 10 --trainable_blocks 2 `
            --run_name $experiment.Name
        if ($LASTEXITCODE -ne 0) { throw "Experiment failed: $($experiment.Name)" }
    }
} finally {
    Pop-Location
}
