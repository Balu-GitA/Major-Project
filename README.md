# Deep Learning-Based Personalized Fashion Recommendation and Smart Digital Wardrobe System

Own-wardrobe outfit recommendation web application. Users upload photographs of clothing they already own and receive personalized outfit recommendations generated **exclusively from their existing wardrobe** (no external shopping/product recommendations).

## Repository
https://github.com/Balu-GitA/Major-Project

## Status (honest)
- Phases 0–9 and 11: implemented; Phase 1 complete after metadata validation.
- Replacement image dataset: **fashion-product catalog** (`ashraq/fashion-product-images-small`, 384x512 derivative), 44,072 real product images with category/gender/usage metadata. Wired in via `training/prepare_fashion_products.py`.
- **Trained and evaluated on leak-free splits:** CNN categorizer held-out **97.99%** accuracy (active class-weighted checkpoint; previous unweighted backup 98.41%); compatibility pseudo-outfit held-out **ROC AUC 0.833 / 76.1%** accuracy; **48 tests pass**. See "Measured Results" and `TEST_REPORT.md`.
- Polyvore metadata/splits remain in `datasets/polyvore/`; official Kaggle images are **not** downloaded, so Polyvore FITB/CP-AUC remain **BLOCKED**.
- The catalog has no outfit labels, so compatibility training uses **weakly supervised pseudo-outfits**. Those metrics are labelled `PSEUDO_OUTFIT_WEAK_SUPERVISION`, never Polyvore benchmark results. No metrics fabricated.
- Colab training notebooks are in `training/notebooks/`.

## Frontend: Closet AI (Streamlit)
Minimal editorial fashion application with neutral palette, responsive clothing gallery, and lookbook-style outfit recommendations. Runs on the existing Streamlit architecture — no framework migration.

- Pages: Overview, My Wardrobe, Add Clothing, Style Studio, Feedback
- Centralized design system: `web_app/styles.py` (design tokens) + `web_app/components.py` (reusable UI)
- Brand: **Closet AI** — "Your wardrobe. Reimagined."
- Responsive from 360px to 1440px; LAN mobile access preserved via `scripts/start.ps1 -Lan`

## Backend: FastAPI + Uvicorn + Pydantic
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
Current: **48 passed, 4 warnings** (2026-12-08).

## AI/Model Notes
- **Categorizer**: uses fine-tuned ResNet18/MobileNetV2 checkpoint only. If checkpoint missing, API returns no auto-category prediction; user can set/correct manually. Checkpoints store `class_to_idx` so logits decode in deployment order.
- **CLIP**: frozen ViT-B/32, 512-dim L2-normalized embedding stored in SQLite.
- **Compatibility**: Transformer encoder + masked mean+std pooling + gated cross-attention + MLP+sigmoid (checkpoint-driven). If checkpoint/embeddings unavailable, the recommendation service uses a clearly labeled **heuristic fallback** (`score_source=heuristic`, `model_loaded=false`). Compatibility metrics on the catalog are weak-supervision pseudo-outfit numbers, not Polyvore benchmarks.

## Measured Results (actual, leak-free splits)
| Component | Metric | Value |
|---|---|---|
| CNN categorizer | Held-out accuracy (3,839 items, backend path) | **97.99%** (macro F1 0.8881; previous unweighted backup 98.41%) |
| Compatibility (pseudo-outfits) | Held-out ROC AUC | 0.833 |
| Compatibility (pseudo-outfits) | Held-out accuracy @ 0.5 | 76.1% |
| CLIP embeddings | Items embedded | 38,836 (512-dim, 0 errors) |

Pseudo-outfit labels are rule-generated from catalog metadata (gender/usage/composition); they are **not** Polyvore FITB/CP-AUC. Full per-class metrics, confusion matrix, baselines and ablations are in `evaluation/results/*.json` and `TEST_REPORT.md`.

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

## Dataset and Evaluation
See `docs/dataset.md` for download and preparation. Do not fabricate results.

Catalog pipeline (real images, weak-supervision compatibility):
```powershell
.\scripts\training\run_fashion_products.ps1
```

Polyvore FITB/CP-AUC (blocked until official images exist):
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