# run_fashion_products.ps1 - offline pipeline for the fashion-product catalog.
#
# Produces real catalog embeddings, a categorizer checkpoint, and a
# *weakly supervised* compatibility checkpoint. It does NOT run the Polyvore
# FITB/CP-AUC benchmarks, because this catalog has no outfit labels.
$ErrorActionPreference = "Stop"
param(
    [int]$Epochs = 10,
    [int]$BatchSize = 8,
    [int]$AccumSteps = 2,
    [string]$Backbone = "resnet18",
    [string]$Unfreeze = "last",
    [switch]$SkipGpuCheck,
    [switch]$SkipPrepare
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$here = $PSScriptRoot

& (Join-Path $here "00_check_disk.ps1")
if (-not $SkipGpuCheck) { & (Join-Path $here "02_verify_gpu.ps1") }
if (-not $SkipPrepare) { & (Join-Path $here "03_prepare_fashion_products.ps1") }
& (Join-Path $here "06_train_categorizer.ps1") `
    -DataRoot "datasets/fashion_product/categorizer" `
    -Epochs $Epochs -BatchSize $BatchSize -AccumSteps $AccumSteps `
    -Backbone $Backbone -Unfreeze $Unfreeze
& (Join-Path $here "07_extract_embeddings.ps1") -Images "datasets/fashion_product/images"
& (Join-Path $here "08_train_compatibility.ps1")
& (Join-Path $here "09_evaluate_pseudo.ps1")

Write-Host "Pipeline complete. Review evaluation/results/pseudo_outfits.json." -ForegroundColor Green
Write-Host "These are weak-supervision metrics, not Polyvore FITB/CP-AUC results." -ForegroundColor Yellow
