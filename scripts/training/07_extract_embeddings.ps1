# 07_extract_embeddings.ps1 — CLIP embeddings for metadata items available in the image root.
$ErrorActionPreference = "Stop"
param(
    [string]$Images = "datasets/polyvore/images",
    [int]$BatchSize = 8,
    [int]$Limit = 0,
    [switch]$NoResume
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$python = Join-Path $repo ".venv-gpu\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "GPU venv not found: $python" }
$idsFile = Join-Path $repo "datasets\processed\available_item_ids.json"

Push-Location $repo
try {
    $args = @(
        "training/extract_embeddings.py",
        "--images", $images,
        "--output", "datasets/processed/embeddings.jsonl",
        "--batch-size", "$BatchSize",
        "--limit", "$Limit"
    )
    if (Test-Path $idsFile) { $args += @("--ids-file", "datasets/processed/available_item_ids.json") }
    if (-not $NoResume) { $args += "--resume" }
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Embedding extraction failed." }
} finally {
    Pop-Location
}
