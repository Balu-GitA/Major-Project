# 04_validate_dataset.ps1 — validate metadata and image availability.
$ErrorActionPreference = "Stop"
param(
    [string]$Images = "datasets/polyvore/images",
    [switch]$Strict
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$python = Join-Path $repo ".venv-gpu\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "GPU venv not found: $python" }

Push-Location $repo
try {
    $args = @(
        "-m", "training.validate_dataset",
        "--root", "datasets/polyvore",
        "--images", $images,
        "--output", "datasets/polyvore/validation.json"
    )
    if ($Strict) { $args += "--strict" }
    & $python @args
    Write-Host "Report: datasets/polyvore/validation.json"
} finally {
    Pop-Location
}
