# start.ps1
# Phase 0/9 — Start the FastAPI backend and Streamlit frontend concurrently.

$ErrorActionPreference = "Continue"

$root = Split-Path -Parent $MyInvocation.MyCommand.Definition
$venvPython = Join-Path $root ".venv\Scripts\python.exe"
$uvicorn = Join-Path $root ".venv\Scripts\uvicorn.exe"
$streamlit = Join-Path $root ".venv\Scripts\streamlit.exe"

Write-Host "=== Fashion Recommendation System — Start ===" -ForegroundColor Cyan

# Backend
Write-Host "Starting FastAPI backend on http://localhost:8000 ..." -ForegroundColor Yellow
Start-Process -FilePath $uvicorn -ArgumentList "backend.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload" -WorkingDirectory $root

# Frontend
Write-Host "Starting Streamlit frontend on http://localhost:8501 ..." -ForegroundColor Yellow
Start-Process -FilePath $streamlit -ArgumentList "run", "web_app\app.py", "--server.port", "8501", "--server.address", "127.0.0.1" -WorkingDirectory $root

Write-Host "`nBoth services started." -ForegroundColor Green
Write-Host "Backend:  http://localhost:8000 (docs: http://localhost:8000/docs)" -ForegroundColor Green
Write-Host "Frontend: http://localhost:8501" -ForegroundColor Green
Write-Host "Run .\scripts\stop.ps1 to stop both services." -ForegroundColor Green
