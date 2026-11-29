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
