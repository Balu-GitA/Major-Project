# stop.ps1
# Phase 0/9 — Stop the FastAPI backend and Streamlit frontend.

$ErrorActionPreference = "Continue"

Write-Host "=== Fashion Recommendation System — Stop ===" -ForegroundColor Cyan

# Stop uvicorn and streamlit processes
$stopped = $false

foreach ($proc in @("uvicorn", "streamlit")) {
    $processes = Get-Process -Name $proc -ErrorAction SilentlyContinue
    if ($processes) {
        Write-Host "Stopping $proc processes ..." -ForegroundColor Yellow
        $processes | Stop-Process -Force
        $stopped = $true
    }
}

if (-not $stopped) {
    Write-Host "No running uvicorn/streamlit processes found." -ForegroundColor Green
} else {
    Write-Host "Services stopped." -ForegroundColor Green
}
