# TEST_REPORT.md

## Automated Test Results (actual)
| Date | Command | Result | Notes |
|---|---|---:|---|
| 2026-11-29 | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | 21 passed, 3 warnings | Baseline implementation |
| 2026-11-30 | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | **23 passed, 3 warnings** | Added 2 dataset-validation/alias tests; warnings: Starlette TestClient httpx deprecation, torch jit FutureWarning |
| 2026-12-01 | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | **23 passed, 3 warnings** | Re-ran after image-resolution changes; same known deprecation warnings |
| 2026-12-04 | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | **23 passed, 3 warnings** | Re-ran after removing Re-PolyVore-specific work; same known deprecation warnings |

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

Preprocessing (`.\.venv\Scripts\python.exe -m training.preprocess --root datasets/polyvore --output datasets/processed`) historically produced:
- `outfits_train.jsonl`: 17,056
- `outfits_valid.jsonl`: 1,391
- `outfits_test.jsonl`: 2,861
- `compatibility_train.jsonl`: 34,112
- `compatibility_val.jsonl`: 2,782
- Records include per-item category maps for the Transformer trainer.

> Note (2026-12-04): generated `datasets/processed/` artifacts were removed during the Re-PolyVore cleanup; regenerate them from metadata once the replacement image dataset is supplied. These counts are metadata-derived and do not imply images were present.

## Local GPU Environment Verification (actual, 2026-12-01)
Command: `.\.venv-gpu\Scripts\python.exe training\verify_gpu.py`

| Check | Result |
|---|---|
| torch / torchvision | `2.14.1+cu126` / `0.29.1+cu126` (CUDA build 12.6) |
| CUDA | available; NVIDIA GeForce RTX 3050 Laptop GPU; compute capability 8.6 |
| Tensor op | PASS (`cuda` matrix multiply + reduction) |
| CNN forward | PASS (ResNet18, weights=None, output `[2, 1000]`) |
| CLIP forward | PASS (ViT-B/32, fp16 on CUDA, output `[1, 512]`) |
| Transformer forward | PASS (`OutfitCompatibilityModel`, output `[2]`, finite) |
| Overall | **PASSED** |

## Phase 10 Evaluation - PENDING / BLOCKED (no fabricated metrics)
| Evaluation | Status | Blocker | Exact next command |
|---|---|---|---|
| FITB Accuracy | PENDING | Replacement image dataset not yet supplied; trained compatibility checkpoint missing | `.\.venv\Scripts\python.exe evaluation/evaluate_fitb.py --dataset datasets/polyvore --images <image-root> --checkpoint backend/checkpoints/compatibility.pt --output evaluation/results/fitb.json` |
| CP AUC | PENDING | Replacement image dataset/checkpoint missing | `.\.venv\Scripts\python.exe evaluation/evaluate_cp_auc.py --dataset datasets/polyvore --images <image-root> --checkpoint backend/checkpoints/compatibility.pt --output evaluation/results/cp_auc.json` |
| Ablation (weather/occasion on/off) | PENDING | Needs fixed wardrobe fixture/DB and reproducible run | `.\.venv\Scripts\python.exe evaluation/ablation_study.py --wardrobe <fixture> --output evaluation/results/ablation.json` |
| Qualitative user ratings (1-5) | PENDING | Requires real demo users/wardrobe session | Collect ratings via UI; export/record mean, count, stddev in `evaluation/results/qualitative.json` |

## Limitations
- The original `.venv` remains CPU-only; GPU work uses the separate `.venv-gpu` (CUDA verified).
- Checkpoints are gitignored runtime artifacts; recommendations use `score_source=heuristic` until trained checkpoints are loaded.
- No image dataset is currently configured; the Re-PolyVore mirror was removed at the user's request. Image-level validation, preprocessing, embeddings, training and FITB/CP evaluation remain blocked until a replacement dataset is supplied and validated.
- Ablation and qualitative ratings remain pending until a fixed fixture and real user rating session are available.
