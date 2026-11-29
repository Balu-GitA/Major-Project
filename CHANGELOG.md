# CHANGELOG.md

## [0.1.0] — 2026-11-29 — Phase 0: Project Setup
### Added
- PROJECT_PLAN.md (immutable project blueprint) + tracking files
- Complete folder structure; git init with remote Balu-GitA/Major-Project
- .gitignore, .env.example, README.md, setup/start/stop scripts
- Backend foundation (FastAPI, SQLite CRUD, routes, services, model/util stubs)
- Frontend foundation (Streamlit app, API client, page stubs)
- Training/evaluation/test/docs skeletons
### Verified
- 10/10 tests pass; all imports OK; torch 2.15.0+cpu, streamlit 1.67.0

## [0.2.0] — 2026-11-29 — Phase 1: Dataset Preparation
### Added
- docs/dataset.md (verified Polyvore sources, structure, license, download instructions)
- training/categories.py (categoryid → 5-category keyword mapping)
- training/dataset.py (Polyvore JSON/JSONL loader: splits, FITB, CP)
- training/preprocess.py (cleaning, leakage check, positive/negative generation, JSONL output)
- training/generate_demo_wardrobe.py (40 clearly-labeled SYNTHETIC placeholder images, runtime-only)
- tests/test_dataset.py (category mapping, cleaning, leakage detection, negatives, end-to-end synthetic preprocessing)
### Verified
- 16/16 tests passing (incl. end-to-end synthetic dataset preprocessing)
- 40 synthetic demo images generated under backend/data/wardrobe_images (gitignored)
### Deviations
- Polyvore dataset not downloaded (external blocker) — recorded in DECISIONS.md
