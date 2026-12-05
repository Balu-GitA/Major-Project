# 06_train_categorizer.ps1 — fine-tune ResNet18/MobileNetV2 on ImageFolder data.
$ErrorActionPreference = "Stop"
param(
    [string]$DataRoot = "datasets/fashion_product/categorizer",
    [int]$Epochs = 10,
    [int]$BatchSize = 8,
    [int]$AccumSteps = 2,
    [string]$Backbone = "resnet18",
    [string]$Unfreeze = "last",
    [string]$Resume = "",
    [switch]$NoAmp
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$python = Join-Path $repo ".venv-gpu\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "GPU venv not found: $python" }

Push-Location $repo
try {
    $args = @(
        "training/train_categorizer.py",
        "--data-root", $DataRoot,
        "--output", "backend/checkpoints/categorizer.pt",
        "--backbone", $Backbone,
        "--unfreeze", $Unfreeze,
        "--epochs", "$Epochs",
        "--batch-size", "$BatchSize",
        "--accum-steps", "$AccumSteps"
    )
    if ($Resume) { $args += @("--resume", $Resume) }
    if ($NoAmp) { $args += "--no-amp" }
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Categorizer training failed." }
} finally {
    Pop-Location
}
