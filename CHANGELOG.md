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

## [0.6.0] — 2026-11-30 — Phase 1 Completion + Colab Notebooks
### Added
- `training/validate_dataset.py`: metadata/split/category/FITB/CP validation and optional image integrity checks (SKIPPED when images absent)
- `tests/test_dataset_validation.py`: filename-alias and metadata-validation tests (total now 23)
- Three Colab training notebooks under `training/notebooks/` (categorizer, CLIP embeddings, compatibility) + notebook README; notebooks are now tracked
- `compatibility_val.jsonl` output with per-item category maps in `training/preprocess.py`

### Fixed
- Loader accepts actual downloaded filenames `fill_in_blank_test.json` / `fashion_compatibility_prediction.txt` as well as README aliases
- FITB `blank_position` validated as 1-based in the original outfit (range `1..len(question)+1`)
- `training_guide.md` uses runnable module commands (`-m training.preprocess`, `-m training.validate_dataset`)

### Verified
- **23 passed, 3 warnings** (`pytest tests/ -q`, 2026-11-30)
- Metadata validation: METADATA_ONLY, 0 errors, 0 leakage, all category IDs resolved
- Strict image validation correctly FAILS with missing `datasets/polyvore/images/`
- Preprocessing produced 34,112 train / 2,782 val compatibility records
- Phase 1 marked COMPLETE; Phase 10 real metrics still BLOCKED pending Kaggle images + checkpoints

## [0.7.0] — 2026-12-01 — Local GPU Training Pipeline
### Added
- Separate `.venv-gpu` with CUDA-enabled torch 2.14.1+cu126 / torchvision 0.29.1+cu126 (original CPU `.venv` preserved)
- `training/verify_gpu.py`: CUDA, tensor-op, CNN, CLIP fp16 and Transformer forward-pass verification
- `training/image_paths.py`: shared stem/category-folder image resolution so a replacement dataset works without code changes
- AMP, gradient accumulation, small batch defaults, worker/pinning controls, checkpoint recovery and resume in CNN + Transformer trainers
- Batched/resumable/filtered CLIP embedding extraction
- Real FITB accuracy and CP-AUC evaluation scripts with explicit skips for incomplete items
- `scripts/training/` PowerShell scripts for the full offline pipeline

### Changed
- `docs/dataset.md` and `docs/training_guide.md` updated for the GPU environment and real evaluation commands
- `.gitignore` ignores `.venv-gpu/`

### Verified
- GPU verification: PASSED for CUDA, tensor op, ResNet18, CLIP ViT-B/32 fp16, and Transformer

## [0.7.1] — 2026-12-04 — Remove Re-PolyVore Dataset Work
### Removed
- Re-PolyVore-specific adapter (`training/prepare_repolyvore.py`) and its pipeline script
- Hard-linked `datasets/categorizer/` tree, derived `available_item_ids.json` / `missing_item_ids.json`, and Re-PolyVore validation report
- Unverified/partial categorizer checkpoints produced by the cancelled run
- Re-PolyVore claims from tracking docs, dataset guide, training guide and evaluation docs

### Kept
- Dataset-agnostic GPU environment, trainers with AMP/gradient accumulation/checkpoint recovery, real FITB/CP-AUC scripts, and generic image-path resolution

### Status
- Replacement image dataset **PENDING** from the user; preprocessing, embeddings, training and real metrics are blocked until it is supplied and validated.
- Tests re-run after cleanup (see `TEST_REPORT.md`).
