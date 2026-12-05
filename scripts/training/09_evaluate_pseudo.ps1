# 09_evaluate_pseudo.ps1 - weak-supervision evaluation on held-out pseudo-outfits.
#
# This is NOT the Polyvore FITB/CP-AUC benchmark. The catalog has no human
# outfit labels, so these metrics only describe the rule-generated pseudo-outfits.
$ErrorActionPreference = "Stop"
param(
    [string]$OutRoot = "datasets/fashion_product",
    [string]$Device = "cpu",
    [int]$Limit = 0
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$python = Join-Path $repo ".venv-gpu\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "GPU venv not found: $python" }
$checkpoint = Join-Path $repo "backend\checkpoints\compatibility.pt"
$embeddings = Join-Path $repo "datasets\processed\embeddings.jsonl"
$records = Join-Path $repo "datasets\processed\compatibility_test.jsonl"
if (-not (Test-Path $checkpoint)) { throw "Checkpoint missing: $checkpoint. Train compatibility model first." }
if (-not (Test-Path $embeddings)) { throw "Embeddings missing: $embeddings. Extract embeddings first." }
if (-not (Test-Path $records)) { throw "Pseudo-outfit records missing: $records. Run 03_prepare_fashion_products.ps1." }

Push-Location $repo
try {
    $args = @(
        "evaluation/evaluate_pseudo_outfits.py",
        "--records", "datasets/processed/compatibility_test.jsonl",
        "--embeddings", "datasets/processed/embeddings.jsonl",
        "--checkpoint", "backend/checkpoints/compatibility.pt",
        "--device", $Device,
        "--output", "evaluation/results/pseudo_outfits.json"
    )
    if ($Limit -gt 0) { $args += @("--limit", "$Limit") }
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Pseudo-outfit evaluation failed." }
    Write-Host "Report: evaluation/results/pseudo_outfits.json"
} finally {
    Pop-Location
}
