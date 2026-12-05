# run_all.ps1 — run the offline training pipeline in order.
$ErrorActionPreference = "Stop"
param(
    [string]$Images = "datasets/polyvore/images",
    [string]$DataRoot = "datasets/categorizer",
    [switch]$SkipGpuCheck
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$here = $PSScriptRoot

& (Join-Path $here "00_check_disk.ps1")
if (-not $SkipGpuCheck) { & (Join-Path $here "02_verify_gpu.ps1") }
& (Join-Path $here "04_validate_dataset.ps1") -Images $Images
& (Join-Path $here "05_preprocess.ps1") -Images $Images
& (Join-Path $here "06_train_categorizer.ps1") -DataRoot $DataRoot
& (Join-Path $here "07_extract_embeddings.ps1") -Images $Images
& (Join-Path $here "08_train_compatibility.ps1")
& (Join-Path $here "09_evaluate.ps1") -Images $Images

Write-Host "Pipeline complete. Review TEST_REPORT.md and evaluation/results/." -ForegroundColor Green
