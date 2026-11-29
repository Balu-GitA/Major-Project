# TEST_REPORT.md

# Testing Results

## Format
Phase | Test | Result | Date | Notes

## Entries
Phase 0 | tests/ (10 tests) | PASS | 2026-11-29 | Baseline
Phase 1 | tests/test_dataset.py (6 tests) | PASS | 2026-11-29 | Synthetic fixture end-to-end
Phase 2 | tests/test_api.py (8 tests) | PASS | 2026-11-29 | Health, upload CRUD, dedupe 409, invalid ext/content/category, missing file, feedback
Phase 2 | tests/test_database.py (2 tests) | PASS | 2026-11-29 | CRUD + category filter (isolated tmp DB)
Phase 7 | tests/test_recommendations.py (2 tests) | PASS | 2026-11-29 | Empty wardrobe; minimal wardrobe produces scored outfits with outfit_id

## Summary
- Automated tests: **21/21 passing** (2026-11-29)
- Backend API tests: passing
- Database tests: passing
- Model tests: passing (placeholders + status behavior)
- Recommendation tests: passing (heuristic fallback, no checkpoints required)
- Dataset/preprocessing tests: passing
- Evaluation (FITB, CP AUC, qualitative, ablation): **PENDING / BLOCKED** — requires downloaded Polyvore dataset + trained checkpoints (see `docs/dataset.md`, `DECISIONS.md`)

## Commands
```powershell
cd D:\balu\Major-Project
.\.venv\Scripts\python.exe -m pytest tests/ -q
```

## Known limitations
- torch CPU-only locally (no CUDA); training targeted for Google Colab.
- No trained categorizer/compatibility checkpoints in repo. Recommendation `score_source` may be `heuristic` until checkpoints+embeddings available.
- Real Polyvore images not present; demo wardrobe images are synthetic placeholders.
