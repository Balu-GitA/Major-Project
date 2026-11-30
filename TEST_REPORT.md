# TEST_REPORT.md

## Automated Test Results (actual)
| Date | Command | Result | Notes |
|---|---|---:|---|
| 2026-11-29 | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | 21 passed, 3 warnings | Baseline implementation |
| 2026-11-30 | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | **23 passed, 3 warnings** | Added 2 dataset-validation/alias tests; warnings: Starlette TestClient httpx deprecation, torch jit FutureWarning |

## Test Coverage by Area
| Area | Tests | Status |
|---|---:|---|
| API (health, upload CRUD, validation, dedupe, feedback) | 8 | PASS |
| Database (CRUD, category filter, isolated tmp DB) | 2 | PASS |
| Dataset/preprocess (mapping, cleaning, leakage, negatives, end-to-end synthetic, filename aliases, validation) | 8 | PASS |
| Models (categorizer/embedder/compatibility placeholder/status behavior) | 3 | PASS |
| Recommendations (empty wardrobe, minimal wardrobe scored outfit) | 2 | PASS |

## Smoke Checks (actual)
| Date | Check | Result |
|---|---|---|
| 2026-11-29 | `TestClient(app).get('/health')` | PASS (`status=ok`, model status exposed) |
| 2026-11-29 | Upload/list via TestClient | PASS (201 upload; `image_url` returned; list returns item) |
| 2026-11-30 | Backend + Streamlit launched | PASS (`/health` 200, frontend HTTP 200) |

## Phase 1 Dataset Validation (actual, 2026-11-30)
Command: `.\.venv\Scripts\python.exe -m training.validate_dataset --root datasets/polyvore`

| Check | Result |
|---|---|
| Files resolved | `train_no_dup.json`, `valid_no_dup.json`, `test_no_dup.json`, `fill_in_blank_test.json`, `fashion_compatibility_prediction.txt`, `category_id.txt` |
| FITB | 3,076 questions; 0 bad `blank_position`; 0 wrong answer-set mismatches; 133 out-of-split distractor IDs (expected) |
| Compatibility prediction | 7,076 samples (3,076 label=1, 4,000 label=0); 133 out-of-split IDs (expected) |
| Leakage | 0 duplicate item IDs, 0 duplicate set IDs across splits |
| Category mapping | 380 category IDs known; all observed IDs resolved; all five wearable categories populated |
| Images | **SKIPPED** - `datasets/polyvore/images/` absent; missing/corrupt counts not fabricated |
| Overall | **METADATA_ONLY** (no metadata errors) |

Strict command `.\.venv\Scripts\python.exe -m training.validate_dataset --root datasets/polyvore --require-images --strict` returns **FAILED** with blocker `images directory not found`, as expected.

Preprocessing (`.\.venv\Scripts\python.exe -m training.preprocess --root datasets/polyvore --output datasets/processed`) produced:
- `outfits_train.jsonl`: 17,056
- `outfits_valid.jsonl`: 1,391
- `outfits_test.jsonl`: 2,861
- `compatibility_train.jsonl`: 34,112
- `compatibility_val.jsonl`: 2,782
- Records include per-item category maps for the Transformer trainer.

## Phase 10 Evaluation - PENDING / BLOCKED (no fabricated metrics)
| Evaluation | Status | Blocker | Exact next command |
|---|---|---|---|
| FITB Accuracy | PENDING | Kaggle images not downloaded (account/auth required); trained compatibility checkpoint missing | `.\.venv\Scripts\python.exe evaluation/evaluate_fitb.py --dataset datasets/polyvore --checkpoint backend/checkpoints/compatibility.pt --output evaluation/results/fitb.json` |
| CP AUC | PENDING | Kaggle images/checkpoint missing | `.\.venv\Scripts\python.exe evaluation/evaluate_cp_auc.py --dataset datasets/polyvore --checkpoint backend/checkpoints/compatibility.pt --output evaluation/results/cp_auc.json` |
| Ablation (weather/occasion on/off) | PENDING | Needs fixed wardrobe fixture/DB and reproducible run | `.\.venv\Scripts\python.exe evaluation/ablation_study.py --wardrobe <fixture> --output evaluation/results/ablation.json` |
| Qualitative user ratings (1-5) | PENDING | Requires real demo users/wardrobe session | Collect ratings via UI; export/record mean, count, stddev in `evaluation/results/qualitative.json` |

## Limitations
- torch CPU-only locally (no CUDA detected); training targeted for Colab.
- No trained categorizer/compatibility checkpoints in repo; recommendations may be `score_source=heuristic`.
- Polyvore metadata is present, but Kaggle images are not; image integrity and real metrics cannot be reported yet.
