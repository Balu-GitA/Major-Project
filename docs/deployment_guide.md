# Deployment Guide (Local Windows)

## Prerequisites
- Python 3.11+
- Internet (OpenWeatherMap, model downloads)
- Optional: NVIDIA CUDA GPU

## Setup
```powershell
.\scripts\setup.ps1
```

## Configure
Copy `.env.example` to `.env` and add your OpenWeatherMap API key (optional; manual fallback available).

## Run
```powershell
.\scripts\start.ps1
```
- Backend: http://localhost:8000 (docs: /docs)
- Frontend: http://localhost:8501

## Stop
```powershell
.\scripts\stop.ps1
```

## Phone Access (same Wi-Fi)
Bind backend/frontend to `0.0.0.0` instead of `127.0.0.1` and access via the PC's local IP. Do not modify firewall settings or expose publicly without permission.

## Ports
Backend 8000, Frontend 8501 (configurable in `.env`).
