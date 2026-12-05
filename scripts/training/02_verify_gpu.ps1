# 02_verify_gpu.ps1 — verify CUDA, tensor ops, CNN/CLIP/Transformer forward passes.
$ErrorActionPreference = "Stop"
param([switch]$SkipClip)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$python = Join-Path $repo ".venv-gpu\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "GPU venv not found: $python. Run 01_setup_gpu_env.ps1 first." }

Push-Location $repo
try {
    if ($SkipClip) {
        & $python training\verify_gpu.py --skip-clip
    } else {
        & $python training\verify_gpu.py
    }
    if ($LASTEXITCODE -ne 0) { throw "GPU verification failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
