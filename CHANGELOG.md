# CHANGELOG.md

## [0.1.0] — 2026-11-29 — Phase 0: Project Setup
- Immutable plan, tracking files, structure, git init, .gitignore/.env.example, scripts, backend/frontend/training/eval skeletons, 10/10 tests passing.

## [0.2.0] — 2026-11-29 — Phase 1: Dataset Preparation
- Verified Polyvore sources/docs, loader, category mapping, preprocessing, leakage checks, negatives, 40 synthetic demo images, 16/16 tests passing.

## [0.3.0] — 2026-11-29 — Phases 2 & 3: Backend + Frontend Foundation
### Added
- Database: `image_hash` column with migration, duplicate lookup, timezone-aware UTC timestamps
- Backend: strict upload validation (extension, size, real image verify), SHA-256 dedupe (409), dominant color extraction, category validation, consistent JSON error handlers
- Frontend: robust `ApiClient` with `ApiError`, Home dashboard metrics, Upload with tags/preview, Wardrobe gallery with filter/edit/delete+confirm, Recommendations/Feedback pages wired to backend

### Verified
- 20/20 tests passing (API CRUD, dedupe, invalid extension/content/category, feedback, dataset, db, models, recommendations)

## [0.4.0] — 2026-11-29 — Phases 4–7: AI Models & Recommendation Engine
### Added
- CNN categorizer: checkpoint-based ResNet18/MobileNetV2 loader/predict/confidence; training script `training/train_categorizer.py`
- CLIP embedder: frozen ViT-B/32, 512-dim L2-normalized embeddings, cached, SQLite BLOB storage; `training/extract_embeddings.py`
- Compatibility model: Transformer encoder + category embeddings + learnable cross-attention query + MLP+sigmoid; checkpoint inference; `training/train_compatibility.py`
- Recommendation service: OpenWeatherMap/manual fallback (no fabricated live weather), occasion filter, bounded candidate generation, dedupe, top-K, feedback persistence, labeled heuristic fallback
- Routes: GET/POST `/recommendations`, feedback endpoints

## [0.5.0] — 2026-11-29 — Phases 8–11: Polish, Docs, Evaluation Status
### Added
- Backend serves wardrobe images at `/wardrobe-images`; `image_url` exposed in schemas/responses
- Docs: README, architecture, API, dataset, training, deployment, user manual, literature review, demo script, viva questions, final delivery report
- Evaluation: runnable PENDING reporters for FITB/CP-AUC/ablation (no fabricated metrics)

### Verified
- **21 passed, 3 warnings** (`pytest tests/ -q`, 2026-11-29)
- Smoke checks: health OK, upload returns `image_url`, evaluation scripts return PENDING with blockers
- Phase 10 real metrics remain BLOCKED pending Polyvore dataset + trained checkpoints
