# 01_setup_gpu_env.ps1 — create/refresh a CUDA-enabled PyTorch environment.
# Python 3.15 is used because download.pytorch.org/whl/cu126 publishes cp315 wheels.
$ErrorActionPreference = "Stop"
param([string]$PythonVersion = "3.15")

$repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$venv = Join-Path $repo ".venv-gpu"
$python = Join-Path $venv "Scripts\python.exe"

Write-Host "=== CUDA GPU environment setup ===" -ForegroundColor Cyan
if (-not (Test-Path $python)) {
    Write-Host "Creating $venv ..." -ForegroundColor Yellow
    & py "-$PythonVersion" -m venv $venv
}
& $python -m pip install --upgrade pip

Write-Host "Installing CUDA PyTorch (cu126) ..." -ForegroundColor Yellow
& $python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision

Write-Host "Installing Python dependencies ..." -ForegroundColor Yellow
$requirements = @("backend\requirements.txt", "web_app\requirements.txt")
foreach ($relative in $requirements) {
    $path = Join-Path $repo $relative
    if (Test-Path $path) {
        & $python -m pip install -r $path
    }
}

Write-Host "Installing OpenAI CLIP ..." -ForegroundColor Yellow
& $python -m pip install "git+https://github.com/openai/CLIP.git"

Write-Host "Verifying GPU ..." -ForegroundColor Yellow
Push-Location $repo
try {
    & $python training\verify_gpu.py
} finally {
    Pop-Location
}
Write-Host "GPU environment ready: $python" -ForegroundColor Green
