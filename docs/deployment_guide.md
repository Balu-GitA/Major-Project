# Deployment Guide (Local Windows)

## Prerequisites
- Python 3.11+
- Internet for package/model downloads and optional OpenWeatherMap
- Optional: NVIDIA CUDA GPU

## Setup
```powershell
cd D:\balu\Major-Project
.\scripts\setup.ps1
Copy-Item .env.example .env
# Edit .env: OPENWEATHERMAP_API_KEY=... (optional)
```

## Run
```powershell
.\scripts\start.ps1
```
Services:
- FastAPI backend: http://127.0.0.1:8000
- Swagger docs: http://127.0.0.1:8000/docs
- Streamlit frontend: http://127.0.0.1:8501

## Stop
```powershell
.\scripts\stop.ps1
```

## Manual Run
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
.\.venv\Scripts\python.exe -m streamlit run web_app\app.py --server.port 8501 --server.address 127.0.0.1
```

## Health Check
```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```
Check `models.*.loaded` and `models.*.error`. Missing checkpoints are expected until training is completed.

## Phone Access (same Wi-Fi, optional)
- Run backend/frontend bound to `0.0.0.0` and use PC LAN IP.
- **Do not** modify firewall rules or expose publicly without explicit approval.
- Keep this local-only by default.

## Troubleshooting
- **Backend not reachable**: ensure uvicorn started; check port 8000.
- **CLIP/torch slow on CPU**: expected; first embedding may download/load model.
- **Recommendations heuristic**: compatibility checkpoint/embeddings missing; this is labeled in response.
- **OpenWeatherMap unavailable**: use manual weather fields; app does not fabricate live weather.

## Data/Secrets
- `.env` contains secrets - never commit.
- `backend/data/wardrobe_images/`, `backend/data/*.db`, `backend/checkpoints/` are runtime/gitignored.