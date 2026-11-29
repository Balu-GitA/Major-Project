# setup.ps1
# Phase 0 — Local environment setup for the Fashion Recommendation System
# Creates a Python virtual environment, installs dependencies, and verifies the environment.

$ErrorActionPreference = "Stop"

Write-Host "=== Fashion Recommendation System — Setup ===" -ForegroundColor Cyan

$root = Split-Path -Parent $MyInvocation.MyCommand.Definition
$venv = Join-Path $root ".venv"

# 1. Create virtual environment if missing
if (-not (Test-Path $venv)) {
    Write-Host "Creating virtual environment at $venv ..." -ForegroundColor Yellow
    python -m venv $venv
} else {
    Write-Host "Virtual environment already exists." -ForegroundColor Green
}

# 2. Determine activation script and pip path
$activate = Join-Path $venv "Scripts\Activate.ps1"
$pip = Join-Path $venv "Scripts\pip.exe"
$python = Join-Path $venv "Scripts\python.exe"

# 3. Upgrade pip
Write-Host "Upgrading pip ..." -ForegroundColor Yellow
& $pip install --upgrade pip

# 4. Install backend dependencies
$backendReq = Join-Path $root "backend\requirements.txt"
if (Test-Path $backendReq) {
    Write-Host "Installing backend dependencies ..." -ForegroundColor Yellow
    & $pip install -r $backendReq
}

# 5. Install frontend dependencies
$frontendReq = Join-Path $root "web_app\requirements.txt"
if (Test-Path $frontendReq) {
    Write-Host "Installing frontend dependencies ..." -ForegroundColor Yellow
    & $pip install -r $frontendReq
}

# 6. Create .env from .env.example if missing
$envFile = Join-Path $root ".env"
$envExample = Join-Path $root ".env.example"
if (-not (Test-Path $envFile)) {
    if (Test-Path $envExample) {
        Write-Host "Creating .env from .env.example ..." -ForegroundColor Yellow
        Copy-Item $envExample $envFile
    }
}

# 7. Ensure runtime directories exist
$dirs = @(
    Join-Path $root "backend\data\wardrobe_images",
    Join-Path $root "backend\checkpoints",
    Join-Path $root "evaluation\results"
)
foreach ($d in $dirs) {
    if (-not (Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
}

# 8. Verify environment
Write-Host "`n=== Environment Verification ===" -ForegroundColor Cyan
& $python --version
& $python -c "import sys; print('Python:', sys.version)"

Write-Host "`nSetup complete." -ForegroundColor Green
Write-Host "Next: .\scripts\start.ps1" -ForegroundColor Green
