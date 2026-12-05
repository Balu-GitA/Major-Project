# 03_prepare_fashion_products.ps1 - adapt the fashion-product catalog to this project.
#
# The raw parquet files must already be downloaded (see docs/dataset.md):
#   datasets/fashion_product/raw_384/train-0000N-of-00005.parquet
#
# This writes real catalog images, item metadata, an ImageFolder tree for the
# categorizer, and weakly supervised pseudo-outfits for compatibility training.
$ErrorActionPreference = "Stop"
param(
    [string]$RawRoot = "datasets/fashion_product/raw_384",
    [string]$OutRoot = "datasets/fashion_product",
    [int]$MaxPerClass = 5000,
    [int]$TrainOutfits = 12000,
    [int]$ValOutfits = 1500,
    [int]$TestOutfits = 1500,
    [int]$MinPool = 8,
    [string]$ProcessedRoot = "datasets/processed",
    [switch]$SkipPseudoOutfits
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$python = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "CPU venv not found: $python" }

Push-Location $repo
try {
    if (-not (Test-Path $RawRoot)) {
        throw "Raw parquet folder not found: $RawRoot. Download the dataset first (docs/dataset.md)."
    }
    & $python -m training.prepare_fashion_products `
        --raw-root $RawRoot --out-root $OutRoot --max-per-class $MaxPerClass
    if ($LASTEXITCODE -ne 0) { throw "Catalog preparation failed." }

    if (-not $SkipPseudoOutfits) {
        & $python -m training.build_pseudo_outfits `
            --items "$OutRoot/items.jsonl" `
            --output $ProcessedRoot `
            --train $TrainOutfits --val $ValOutfits --test $TestOutfits --min-pool $MinPool
        if ($LASTEXITCODE -ne 0) { throw "Pseudo-outfit generation failed." }

        # The generic embedding/evaluation scripts read these shared paths.
        New-Item -ItemType Directory -Force -Path $ProcessedRoot | Out-Null
        Copy-Item "$OutRoot/available_item_ids.json" "$ProcessedRoot/available_item_ids.json" -Force
        Copy-Item "$OutRoot/items.jsonl" "$ProcessedRoot/items.jsonl" -Force
    }
} finally {
    Pop-Location
}
