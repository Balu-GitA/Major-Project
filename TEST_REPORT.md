# TEST_REPORT.md

## Automated Test Results (actual)
| Date | Command | Result | Notes |
|---|---|---:|---|
| 2026-11-29 | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | **21 passed, 3 warnings** | Warnings: Starlette TestClient httpx deprecation, torch jit FutureWarning |

## Test Coverage by Area
| Area | Tests | Status |
|---|---:|---|
| API (health, upload CRUD, validation, dedupe, feedback) | 8 | PASS |
| Database (CRUD, category filter, isolated tmp DB) | 2 | PASS |
| Dataset/preprocess (mapping, cleaning, leakage, negatives, end-to-end synthetic) | 6 | PASS |
| Models (categorizer/embedder/compatibility placeholder/status behavior) | 3 | PASS |
| Recommendations (empty wardrobe, minimal wardrobe scored outfit) | 2 | PASS |

## Smoke Checks (actual)
| Date | Check | Result |
|---|---|---|
| 2026-11-29 | `TestClient(app).get('/health')` | PASS (`status=ok`, model status exposed) |
| 2026-11-29 | Upload/list via TestClient | PASS (201 upload; `image_url` returned; list returns item) |

## Phase 10 Evaluation - PENDING / BLOCKED (no fabricated metrics)
| Evaluation | Status | Blocker | Exact next command |
|---|---|---|---|
| FITB Accuracy | PENDING | Polyvore metadata/splits downloaded locally (`datasets/polyvore`, gitignored). **Kaggle images not downloaded (account/auth required)**; trained compatibility checkpoint missing | `.\.venv\Scripts\python.exe evaluation/evaluate_fitb.py --dataset datasets/polyvore --checkpoint backend/checkpoints/compatibility.pt --output evaluation/results/fitb.json` |
| CP AUC | PENDING | Metadata present; Kaggle images/checkpoint missing | `.\.venv\Scripts\python.exe evaluation/evaluate_cp_auc.py --dataset datasets/polyvore --checkpoint backend/checkpoints/compatibility.pt --output evaluation/results/cp_auc.json` |
| Ablation (weather/occasion on/off) | PENDING | Needs fixed wardrobe fixture/DB and reproducible run | `.\.venv\Scripts\python.exe evaluation/ablation_study.py --wardrobe <fixture> --output evaluation/results/ablation.json` |
| Qualitative user ratings (1-5) | PENDING | Requires real demo users/wardrobe session | Collect ratings via UI; export/record mean, count, stddev in `evaluation/results/qualitative.json` |

## Limitations
- torch CPU-only locally (no CUDA detected).
- No trained categorizer/compatibility checkpoints in repo; recommendations may be `score_source=heuristic`.
- Polyvore not downloaded; dataset-dependent evaluation not run.