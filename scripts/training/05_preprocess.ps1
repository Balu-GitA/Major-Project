# 05_preprocess.ps1 — generate compatibility samples and available-image IDs.
$ErrorActionPreference = "Stop"
param([string]$Images = "datasets/polyvore/images")

$repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$python = Join-Path $repo ".venv-gpu\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "GPU venv not found: $python" }

Push-Location $repo
try {
    & $python -m training.preprocess --root datasets/polyvore --images $images --output datasets/processed
    if ($LASTEXITCODE -ne 0) { throw "Preprocessing failed." }
} finally {
    Pop-Location
}
