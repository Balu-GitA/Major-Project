# Deep Learning-Based Personalized Fashion Recommendation and Smart Digital Wardrobe System

An own-wardrobe outfit recommendation web application. Users upload photographs of clothing they already own and receive personalized outfit recommendations generated exclusively from their existing wardrobe.

## Repository
https://github.com/Balu-GitA/Major-Project

## Tech Stack
- Frontend: Streamlit
- Backend: FastAPI + Uvicorn
- Database: SQLite
- AI: PyTorch, ResNet18/MobileNetV2, CLIP ViT-B/32, Transformer compatibility model
- Weather: OpenWeatherMap API

## Project Plan
See `PROJECT_PLAN.md` (immutable blueprint) and tracking files (`PROGRESS.md`, `TASKS.md`, `CHANGELOG.md`, `DECISIONS.md`, `TEST_REPORT.md`).

## Local Setup (Windows)

### Prerequisites
- Python 3.11+
- Internet (for OpenWeatherMap and model downloads)
- Optional: NVIDIA CUDA GPU for faster training/inference

### 1. Clone
```powershell
git clone https://github.com/Balu-GitA/Major-Project.git
cd Major-Project
```

### 2. Setup environment
```powershell
.\scripts\setup.ps1
```

### 3. Configure environment
Copy `.env.example` to `.env` and add your OpenWeatherMap API key (or leave blank for manual weather fallback).

### 4. Run the application
```powershell
.\scripts\start.ps1
```
- Backend (FastAPI): http://localhost:8000
- Frontend (Streamlit): http://localhost:8501
- API docs: http://localhost:8000/docs

### 5. Stop
```powershell
.\scripts\stop.ps1
```

## Folder Structure
See `PROJECT_PLAN.md` §34.

## License
Educational / academic major project.
