# 09_evaluate.ps1 — run real FITB and CP-AUC evaluations with trained artifacts.
$ErrorActionPreference = "Stop"
param(
    [string]$Images = "datasets/polyvore/images",
    [int]$Limit = 0,
    [string]$Device = "cpu"
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$python = Join-Path $repo ".venv-gpu\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "GPU venv not found: $python" }
$checkpoint = Join-Path $repo "backend\checkpoints\compatibility.pt"
$embeddings = Join-Path $repo "datasets\processed\embeddings.jsonl"
if (-not (Test-Path $checkpoint)) { throw "Checkpoint missing: $checkpoint. Train compatibility model first." }
if (-not (Test-Path $embeddings)) { throw "Embeddings missing: $embeddings. Extract embeddings first." }

Push-Location $repo
try {
    $common = @(
        "--dataset", "datasets/polyvore",
        "--images", $images,
        "--embeddings", "datasets/processed/embeddings.jsonl",
        "--checkpoint", "backend/checkpoints/compatibility.pt",
        "--device", $Device
    )
    if ($Limit -gt 0) { $common += @("--limit", "$Limit") }

    & $python evaluation\evaluate_fitb.py @common --output evaluation\results\fitb.json
    & $python evaluation\evaluate_cp_auc.py @common --output evaluation\results\cp_auc.json
    Write-Host "Reports: evaluation/results/fitb.json, evaluation/results/cp_auc.json"
} finally {
    Pop-Location
}
