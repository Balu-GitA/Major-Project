# start.ps1
# Phase 0/9+ — Start the FastAPI backend and Streamlit frontend concurrently.
# Pass -Lan to bind 0.0.0.0 for same-Wi-Fi mobile browser testing (local-only by default).

param(
    [switch]$Lan
)

$ErrorActionPreference = "Continue"

$root = Split-Path -Parent $MyInvocation.MyCommand.Definition
$root = Split-Path -Parent $root
$uvicorn = Join-Path $root ".venv\Scripts\uvicorn.exe"
$streamlit = Join-Path $root ".venv\Scripts\streamlit.exe"

$bindHost = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }

Write-Host "=== Fashion Recommendation System — Start ===" -ForegroundColor Cyan

# Backend
Write-Host "Starting FastAPI backend on http://${bindHost}:8000 ..." -ForegroundColor Yellow
Start-Process -FilePath $uvicorn -ArgumentList "backend.main:app", "--host", $bindHost, "--port", "8000", "--reload" -WorkingDirectory $root

# Frontend
Write-Host "Starting Streamlit frontend on http://${bindHost}:8501 ..." -ForegroundColor Yellow
Start-Process -FilePath $streamlit -ArgumentList "run", "web_app\app.py", "--server.port", "8501", "--server.address", $bindHost -WorkingDirectory $root

Write-Host "`nBoth services started." -ForegroundColor Green
Write-Host "Backend:  http://127.0.0.1:8000 (docs: http://127.0.0.1:8000/docs)" -ForegroundColor Green
Write-Host "Frontend: http://127.0.0.1:8501" -ForegroundColor Green
if ($Lan) {
    $ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notmatch "^127\.|^169\.254\." } |
        Select-Object -ExpandProperty IPAddress
    foreach ($ip in $ips) {
        Write-Host "LAN Mobile URL: http://${ip}:8501" -ForegroundColor Cyan
    }
}
Write-Host "Run .\scripts\stop.ps1 to stop both services." -ForegroundColor Green
