# TEST_REPORT.md

# Testing Results

## Format
Phase | Test | Result | Date | Notes

## Entries
Phase 0 | tests/ (10 tests) | PASS | 2026-11-29 | api(4), database(2), models(3), recommendations(1)
Phase 1 | tests/test_dataset.py (6 tests) | PASS | 2026-11-29 | category mapping, cleaning, leakage detection, negatives, missing-file guard, end-to-end synthetic preprocessing
Phase 1 | training/generate_demo_wardrobe.py | PASS | 2026-11-29 | Generated 40 SYNTHETIC placeholder images (runtime, gitignored)

## Summary
- Automated tests: 16/16 passing
- Backend API tests: passing
- Database tests: passing
- Model tests: passing (placeholders)
- Recommendation tests: passing (placeholder returns empty)
- Dataset/preprocessing tests: passing (incl. end-to-end synthetic fixture)
- Evaluation (FITB, CP AUC, qualitative, ablation): PENDING — requires downloaded Polyvore dataset + trained checkpoints (external blocker, see DECISIONS.md)

## Known limitations
- torch is CPU-only (no CUDA detected locally); training targeted for Google Colab
- Real Polyvore images not present; demo wardrobe images are synthetic placeholders
