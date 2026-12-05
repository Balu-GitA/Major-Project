# 08_train_compatibility.ps1 — train the Transformer compatibility checkpoint.
$ErrorActionPreference = "Stop"
param(
    [int]$Epochs = 10,
    [int]$BatchSize = 16,
    [int]$AccumSteps = 2,
    [string]$Resume = "",
    [switch]$NoAmp
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$python = Join-Path $repo ".venv-gpu\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "GPU venv not found: $python" }

Push-Location $repo
try {
    $args = @(
        "training/train_compatibility.py",
        "--train", "datasets/processed/compatibility_train.jsonl",
        "--val", "datasets/processed/compatibility_val.jsonl",
        "--embeddings", "datasets/processed/embeddings.jsonl",
        "--output", "backend/checkpoints/compatibility.pt",
        "--epochs", "$Epochs",
        "--batch-size", "$BatchSize",
        "--accum-steps", "$AccumSteps"
    )
    if ($Resume) { $args += @("--resume", $Resume) }
    if ($NoAmp) { $args += "--no-amp" }
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Compatibility training failed." }
} finally {
    Pop-Location
}
