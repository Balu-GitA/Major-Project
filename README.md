# Deep Learning-Based Personalized Fashion Recommendation and Smart Digital Wardrobe System

Own-wardrobe outfit recommendation web application. Users upload photographs of clothing they already own and receive personalized outfit recommendations generated **exclusively from their existing wardrobe** (no external shopping/product recommendations).

## Repository
https://github.com/Balu-GitA/Major-Project

## Status (honest)
- Phases 0–9 and 11: implemented; Phase 1 complete after metadata validation.
- Polyvore metadata/splits downloaded locally; Kaggle images are **not** downloaded (account/auth required), so image validation is SKIPPED.
- Phase 10 (FITB/CP-AUC/ablation/qualitative): **PENDING/BLOCKED** — requires Kaggle images + trained checkpoints. No metrics fabricated.
- Colab training notebooks are in `training/notebooks/`.

## Tech Stack
- Frontend: Streamlit (lightweight; no DL models loaded in frontend)
- Backend: FastAPI + Uvicorn + Pydantic
- Database: SQLite
- AI: PyTorch, Torchvision, ResNet18/MobileNetV2 (categorizer), CLIP ViT-B/32 (embeddings), Transformer encoder + learnable cross-attention + MLP (compatibility)
- Weather: OpenWeatherMap API (manual fallback when unavailable)

## Architecture
```text
Browser -> Streamlit Frontend -> FastAPI Backend -> SQLite / AI Models -> Recommendation Engine -> Frontend
```
See `docs/architecture.md` and immutable `PROJECT_PLAN.md`.

## Local Setup (Windows)
### Prerequisites
- Python 3.11+ (tested with 3.15 venv in workspace)
- Optional: NVIDIA CUDA GPU for faster training/inference
- Optional: OpenWeatherMap API key

### Setup
```powershell
git clone https://github.com/Balu-GitA/Major-Project.git
cd Major-Project
.\scripts\setup.ps1
Copy-Item .env.example .env  # edit OPENWEATHERMAP_API_KEY if available
```

### Run
```powershell
.\scripts\start.ps1
```
- Backend: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs
- Frontend: http://127.0.0.1:8501

### Stop
```powershell
.\scripts\stop.ps1
```

## Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q
```
Current: **23 passed, 3 warnings** (2026-11-30).

## AI/Model Notes
- **Categorizer**: uses fine-tuned ResNet18/MobileNetV2 checkpoint only. If checkpoint missing, API returns no auto-category prediction; user can set/correct manually.
- **CLIP**: frozen ViT-B/32, 512-dim L2-normalized embedding stored in SQLite.
- **Compatibility**: Transformer + learnable cross-attention + MLP+sigmoid. If checkpoint/embeddings unavailable, recommendation service uses a clearly labeled **heuristic fallback** (`score_source=heuristic`, `model_loaded=false`).

## Training (offline; not during API requests)
See `docs/training_guide.md`, `training/notebooks/README.md`, and `training/`.
```powershell
# Validate downloaded metadata (and images once present)
.\.venv\Scripts\python.exe -m training.validate_dataset --root datasets/polyvore
.\.venv\Scripts\python.exe -m training.validate_dataset --root datasets/polyvore --require-images --strict

# Prepare compatibility train/val samples
.\.venv\Scripts\python.exe -m training.preprocess --root datasets/polyvore --output datasets/processed

# Categorizer (ImageFolder: train/val with Tops Bottoms Shoes Outerwear Accessories)
.\.venv\Scripts\python.exe training/train_categorizer.py --data-root <path> --output backend/checkpoints/categorizer.pt

# CLIP embeddings extraction
.\.venv\Scripts\python.exe training/extract_embeddings.py --images <dir> --output datasets/processed/embeddings.jsonl

# Compatibility Transformer
.\.venv\Scripts\python.exe training/train_compatibility.py --train <train.jsonl> --val <val.jsonl> --embeddings <embeddings.jsonl> --output backend/checkpoints/compatibility.pt
```

## Evaluation (pending until data/checkpoints available)
See `docs/dataset.md`. Do not fabricate results.
```powershell
.\.venv\Scripts\python.exe evaluation/evaluate_fitb.py --help
.\.venv\Scripts\python.exe evaluation/evaluate_cp_auc.py --help
.\.venv\Scripts\python.exe evaluation/ablation_study.py --help
```

## Documentation
- `PROJECT_PLAN.md` (immutable blueprint)
- `PROGRESS.md`, `TASKS.md`, `CHANGELOG.md`, `DECISIONS.md`, `TEST_REPORT.md`
- `docs/architecture.md`, `docs/api_documentation.md`, `docs/dataset.md`, `docs/training_guide.md`, `docs/deployment_guide.md`, `docs/user_manual.md`, `docs/literature_review.md`, `docs/demo_script.md`, `docs/viva_questions.md`
- Colab notebooks: `training/notebooks/01_cnn_categorizer_training.ipynb`, `02_clip_embeddings_extraction.ipynb`, `03_transformer_compatibility_training.ipynb`

## Security/Privacy
- No secrets committed (`.env` gitignored; `.env.example` placeholders only).
- Wardrobe images/DB/checkpoints/venv gitignored.
- Image upload validation (type/size/real image), path traversal prevention, local-by-default storage.

## License
Educational / academic major project.