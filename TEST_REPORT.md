# TEST_REPORT.md

## Automated Test Results (actual)
| Date | Command | Result | Notes |
|---|---|---:|---|
| 2026-11-29 | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | 21 passed, 3 warnings | Baseline implementation |
| 2026-11-30 | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | **23 passed, 3 warnings** | Added 2 dataset-validation/alias tests; warnings: Starlette TestClient httpx deprecation, torch jit FutureWarning |
| 2026-12-01 | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | **23 passed, 3 warnings** | Re-ran after image-resolution changes; same known deprecation warnings |
| 2026-12-04 | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | **23 passed, 3 warnings** | Re-ran after removing Re-PolyVore-specific work; same known deprecation warnings |
| 2026-12-04 | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | **30 passed, 3 warnings** | Added 7 catalog tests (mapping, split determinism, pseudo-outfit composition/negatives); same known warnings |
| 2026-12-05 | `.\.venv\Scripts\python.exe -m pytest tests/ -q` | **41 passed, 4 warnings** | Added compatibility architecture/padding/checkpoint tests and 4 split-dedupe tests; extra warning: PyTorch nested-tensor prototype notice |
| 2026-12-05 | `.\.venv\Scripts\python.exe -m pytest -q` | **46 passed, 4 warnings** | Added 5 Phase D app-quality tests (`tests/test_app_quality.py`: CRUD, weather fallback, heuristic vs transformer labels, owned-only, path traversal, frontend compile) |
| 2026-12-05 | `.\.venv\Scripts\python.exe -m pytest -q` | **48 passed, 4 warnings** | Added occasion constraint/graceful-fallback test and user feedback analyzer pipeline test |
| 2026-12-08 | `.\.venv\Scripts\python.exe -m pytest -q` | **48 passed, 4 warnings** | Frontend redesign (Closet AI); no test regressions; all existing tests pass |

## UI Redesign Verification (actual, 2026-12-08)
Frontend redesigned to **Closet AI** — premium minimal editorial fashion aesthetic. Verified via browser automation on all 5 pages:

| Page | Status | Notes |
|------|--------|-------|
| Overview | PASS | Closet AI branding, welcome hero, primary/secondary actions, wardrobe glance, recently added gallery |
| My Wardrobe | PASS | Responsive clothing grid, category filter, sort, edit/delete with confirmation |
| Add Clothing | PASS | Drag-and-drop upload area, image preview, category/formality/season, save action, duplicate handling |
| Style Studio | PASS | Occasion/weather controls, "Find my outfit", lookbook layout, compatibility score, rating, scoring details |
| Feedback | PASS | Outfit ID input, 1–5 rating, submit, confirmation, feedback history |

| Check | Result |
|---|---|
| All 5 pages load without errors | **PASS** (browser automation snapshot verified) |
| Backend `/health` reachable | **PASS** (`status=ok`) |
| All 3 trained checkpoints load on demand | **PASS** (categorizer, compatibility, embedder) |
| End-to-end: upload → recommendations → feedback | **PASS** (transformer-scored looks 0.72/0.70, feedback stored) |
| Mobile-responsive CSS (768px / 480px breakpoints) | **PASS** (design system includes media queries) |
| Existing automated test suite | **48 passed, 4 warnings** |

## Test Coverage by Area
| Area | Tests | Status |
|---|---:|---|
| API (health, upload CRUD, validation, dedupe, feedback) | 8 | PASS |
| Database (CRUD, category filter, isolated tmp DB) | 2 | PASS |
| Dataset/preprocess (mapping, cleaning, leakage, negatives, end-to-end synthetic, filename aliases, validation) | 8 | PASS |
| Models (categorizer order, embedder placeholder, compatibility forward/padding/checkpoint round-trip/status) | 10 | PASS |
| Recommendations (empty wardrobe, minimal wardrobe scored outfit) | 2 | PASS |
| Catalog preparation (mapping, split determinism, pseudo-outfit composition/negatives) | 7 | PASS |
| Split dedupe (content-hash assignment, determinism, ratio, spanning-group audit) | 4 | PASS |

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
| Ablation (weather/occasion on/off) | **PASSED** (20-item held-out catalog fixture) | None | `.\.venv\Scripts\python.exe evaluation/ablation_study.py --from-catalog --checkpoint backend/checkpoints/compatibility.pt --output evaluation/results/ablation.json` |
| Qualitative user ratings (1-5) | PENDING | Requires real demo users/wardrobe session | Collect ratings via UI; export/record mean, count, stddev in `evaluation/results/qualitative.json` |

## Limitations
- The original `.venv` remains CPU-only; GPU work uses the separate `.venv-gpu` (CUDA verified).
- Checkpoints are gitignored runtime artifacts. When both the compatibility checkpoint and item embeddings are present the service reports `score_source=transformer+context`; otherwise it falls back to a clearly labeled `score_source=heuristic`.
- Polyvore FITB/CP-AUC remain blocked: official Polyvore images are absent and the replacement catalog has no outfit labels or matching item ids.
- Catalog compatibility results are weak supervision over rule-generated pseudo-outfits, not a human-curated benchmark.
- Qualitative user ratings remain pending until a real user rating session is available.
- Outerwear categorization has low held-out recall (0.46) because the class has few unique examples; the model still predicts it rarely.

## Catalog Dataset Preparation (actual, 2026-12-04)
Commands:
```powershell
.\.venv\Scripts\python.exe -m training.download_fashion_products
.\.venv\Scripts\python.exe -m training.prepare_fashion_products --raw-root datasets/fashion_product/raw_384 --out-root datasets/fashion_product --max-per-class 4000
.\.venv\Scripts\python.exe -m training.build_pseudo_outfits --items datasets/fashion_product/items.jsonl --output datasets/processed --train 12000 --val 1500 --test 1500 --min-pool 8
```

| Check | Result |
|---|---|
| Parquet shards | 5/5 downloaded; 2,030,920,858 bytes (size-verified) |
| Source rows | 44,072 |
| Wearable items kept | 38,836 |
| Corrupt images | 0 |
| Skipped non-fashion | 2,270 |
| Skipped unsupported article types | 2,966 (Dresses, Sarees, innerwear, nightwear, etc.; counted in `summary.json`) |
| Categories | Tops 15,286 / Bottoms 2,701 / Shoes 9,209 / Outerwear 299 / Accessories 11,341 |
| Item-level splits | train 31,070 / val 3,927 / test 3,839 (item ids disjoint) |
| Split leak audit | 616 duplicate-image groups (742 extra items); **after content-hash regroup, 0 groups span splits** (`datasets/fashion_product/split_dedupe_audit.json`) |
| Image sizes | 38,820 at 384x512 plus 16 near-size variants |
| Pseudo-outfits | 12,000 train / 1,500 val / 1,500 test positives; 12,000 / 1,500 / 1,500 matched negatives |
| Negative rules | gender-mismatch 5,705 + usage-mismatch 6,295 (train) |

> **2026-12-05 data-quality correction:** Splits were originally hashed from item id, which placed 259 duplicate-image groups (591 items) across split boundaries — 64 test images were byte-identical to training images. Splits now hash image content (`training/prepare_fashion_products.py`, `training/regroup_splits_by_image.py`). The audit reports `groups_spanning_splits: 0`. Models were retrained on the corrected splits; only post-fix numbers are reported below.

## Catalog Training / Evaluation (actual, 2026-12-04)
Commands:
```powershell
.\.venv-gpu\Scripts\python.exe training\train_categorizer.py --data-root datasets\fashion_product\categorizer --output backend\checkpoints\categorizer.pt --epochs 6 --batch-size 16 --max-per-class 3000 --unfreeze last
.\.venv-gpu\Scripts\python.exe training\extract_embeddings.py --images datasets\fashion_product\images --output datasets\processed\embeddings.jsonl --ids-file datasets\processed\available_item_ids.json --batch-size 16 --device cuda
.\.venv-gpu\Scripts\python.exe training\train_compatibility.py --train datasets\processed\compatibility_train.jsonl --val datasets\processed\compatibility_val.jsonl --embeddings datasets\processed\embeddings.jsonl --output backend\checkpoints\compatibility.pt --epochs 6 --batch-size 16
.\.venv-gpu\Scripts\python.exe evaluation\evaluate_pseudo_outfits.py --records datasets\processed\compatibility_test.jsonl --embeddings datasets\processed\embeddings.jsonl --checkpoint backend\checkpoints\compatibility.pt --output evaluation\results\pseudo_outfits.json
```

| Model | Metric | Result | Notes |
|---|---|---:|---|
| CNN Categorizer | Train-tree val accuracy | **98.91%** | Fine-tuned ResNet18, 6 epochs, corrected leak-free tree |
| CNN Categorizer | **Held-out test accuracy (active `categorizer.pt`)** | **97.99%** | Class-weighted + strong aug, promoted; 3,839 items, 0 hash overlap |
| CNN Categorizer | Held-out macro / weighted F1 (active) | **0.8881** / **0.9801** | Outerwear recall improved 0.4615 → 0.5385 |
| CNN Categorizer | Held-out test accuracy (backup `categorizer.backup_prev.pt`) | **98.41%** | Previous unweighted checkpoint; preserved for reference |
| CLIP Embeddings | Count | 38,836 | 512-dim vectors; 0 errors |
| Compatibility | Held-out ROC AUC (pseudo) | **0.833** | Weak supervision; leak-free splits |
| Compatibility | Held-out accuracy (pseudo) | **76.1%** | Threshold 0.5 |

### CNN categorizer held-out evaluation (actual, 2026-12-05)

Two checkpoints exist. **`categorizer.pt` is the active one loaded by the backend** (class-weighted + strong augmentation, selected on validation `val_macro_f1=0.9188`). The previous unweighted checkpoint is preserved as `categorizer.backup_prev.pt`.

**Active `categorizer.pt` (promoted):**
```powershell
.\.venv\Scripts\python.exe evaluation\evaluate_categorizer.py `
    --checkpoint backend\checkpoints\categorizer.pt --check-image-hashes `
    --output evaluation\results\categorizer_test.json
```
Command evaluates `categorizer.pt` on 3,839 held-out test items through the backend `Categorizer.predict` path.

| Check | Result |
|---|---|
| Samples scored | 3,839 / 3,839 (0 missing) |
| Item-id overlap (test vs train / val) | 0 / 0 |
| Exact image-hash overlap (test vs train / val) | **0 / 0** (duplicates within test: 74) |
| Checkpoint `class_to_idx` | `{Tops:0, Bottoms:1, Shoes:2, Outerwear:3, Accessories:4}` |
| **Accuracy** | **97.99%** |
| Precision / recall / F1 (macro) | 0.8827 / 0.8941 / 0.8881 |
| Precision / recall / F1 (weighted) | 0.9804 / 0.9799 / 0.9801 |
| Mean confidence | see `evaluation/results/categorizer_test.json` |

Per-class (active `categorizer.pt`):

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Tops | 0.974 | 0.986 | 0.980 | 1,537 |
| Bottoms | 0.970 | 0.981 | 0.975 | 263 |
| Shoes | 0.997 | 0.997 | 0.997 | 887 |
| Outerwear | 0.483 | 0.538 | 0.509 | 26 |
| Accessories | 0.990 | 0.969 | 0.979 | 1,126 |

Confusion matrix (rows = truth, cols = Tops/Bottoms/Shoes/Outerwear/Accessories):
```
[[1515,   2,   0,   6,  14],
 [   3, 257,   1,   0,   2],
 [   0,   0, 880,   1,   6],
 [  13,   0,   0,  12,   1],
 [   8,   2,   1,   1, 1114]]
```
Outerwear recall improved from 0.4615 (backup) to **0.5385** (active); most Outerwear errors are predicted as Tops because only 26 held-out items exist (245 train images).

**Backup `categorizer.backup_prev.pt` (unweighted, reference):** held-out test accuracy **98.41%**, macro F1 0.893, weighted F1 0.984, Outerwear recall 0.4615 / F1 0.522. Kept only for comparison; not loaded by the backend.

### Compatibility architecture ablation (actual, identical 8,000-train split)
| Model | Val AUC | Test AUC |
|---|---:|---:|
| MLP on masked mean embedding | 0.690 | 0.641 |
| Transformer encoder, no cross-attention | 0.551 | 0.515 |
| Transformer, legacy single-query cross-attention | 0.540 | 0.501 |
| Transformer, mean+std + gated cross-attention | 0.821 | 0.800 |
| **Full trained checkpoint (24,000 train items)** | — | **0.833** |

Cheap baselines on the same held-out pseudo-outfit split: random 0.486, rule (color/composition) 0.466, CLIP mean cosine 0.565, logistic regression (mean+std, C=0.01) 0.685. The corrected model beats every baseline. Capacity check on 128 real pseudo-outfits: all variants reach train AUC 0.98-1.00 but held-out AUC stays near chance, confirming the remaining ceiling is the weak label signal, not a broken model.

> **Note on compatibility:** The original 6-epoch run scored ROC AUC 0.508 (chance). That was an **architecture defect** — a single cross-attention query with full-scale `N(0,1)` category embeddings collapsed scores to a constant. The head was replaced with masked mean+std pooling plus a gate-initialized cross-attention term (`pooling=mean_std_gated_cross`, `category_scale=0.1`, `category_init_std=0.02`); the same data/splits then reach AUC 0.833. These are **weak-supervision pseudo-outfit** numbers, never Polyvore FITB/CP-AUC.

## Backend End-to-End Verification (actual, 2026-12-05)
Fresh isolated DB; real catalog test images uploaded; CPU inference path.

| Check | Result |
|---|---|
| `GET /health` | 200, `status=ok`, models reported |
| Upload 4 owned items (Tops/Bottoms/Shoes/Accessories) | 201, CLIP embedding stored, categories correct |
| Auto-categorize (category omitted) on 12 fresh test images | **12/12 correct** across Tops/Bottoms/Shoes/Outerwear |
| `GET /recommendations` (Casual, 22C Clear) | 200; 2 outfits; `model_loaded=true`; `score_source=transformer+context` |
| Recommendations ⊆ owned wardrobe | **true** (no external items) |
| `Formal` + Rain + 3C | 200; context `season=winter`, manual weather fallback |
| Explanation text | includes occasion, weather summary, and scoring source |

### Extended Context Evaluation (actual, 2026-12-05)
Command:
```powershell
.\.venv\Scripts\python.exe evaluation\extended_context_eval.py --checkpoint backend\checkpoints\compatibility.pt --output evaluation\results\extended_context_eval.json
```
3 independent disjoint 20-item held-out fixtures (60 distinct test items) × 3 occasions (`Casual`, `Formal`, `Party`) × 4 weather conditions (`hot`, `clear`, `rainy`, `cold`) = 36 runs (`evaluation/results/extended_context_eval.json`):
- **Weather rules:** `0` weather violations; `100%` season match rate across all 4 weather conditions; `outerwear_rate` rises from `0.0` (`hot`/`clear`) to `0.2444` (`rainy`/`cold`), with `topk_set_overlap = 0.0` and `top1_changed = true` in all 3 fixtures.
- **Occasion rules:** `Formal`/`Party` vs `Casual` shifted scores (`-0.0189` to `-0.0511`) without changing top-K (`topk_set_overlap = 1.0`), because `recommendation_service.py` applies a soft 25% occasion blend (`0.75 * transformer + 0.25 * occasion_score`), permitting `16` `party`-tagged items in `Formal` runs when Transformer margins dominate.

### Updated Occasion & CNN Experiments (actual, 2026-12-05)
- **Occasion constraints + configurable rerank (`occasion_rerank_weight=0.35`, `evaluation/results/extended_context_eval.json`):** `total_occasion_rule_violations` dropped from **16 to 0** across all 36 runs; occasion match rates improved for `Casual` (`0.5667 -> 0.6333`), `Formal` (`0.4111 -> 0.4445`), and `Party` (`0.1778 -> 0.2222`), with `0` weather violations and graceful fallback when no compliant items exist.
- **CNN Outerwear imbalance experiments (selected on validation split `3,927` items, `28` Outerwear):**
  - Baseline (`categorizer.backup_prev.pt`): `val_acc 0.9885`, `val_macro_f1 0.9141`, `val_outerwear_f1 0.6038`.
  - Class-weighted + strong aug (`--class-weighted --strong-aug --select-by macro_f1`, promoted to `categorizer.pt`): `val_acc 0.9837`, `val_macro_f1 0.9188`, `val_outerwear_f1 0.6471`.
  - Balanced sampler + strong aug (`--balanced-sampler --strong-aug --select-by macro_f1`): `val_acc 0.9778`, `val_macro_f1 0.9087`, `val_outerwear_f1 0.6222`.
  - **Promoted checkpoint held-out test (`evaluation/results/categorizer_test.json`, 3,839 items, 0 hash overlap):** accuracy **97.99%**, macro F1 **0.8881**, weighted F1 **0.9801**, Outerwear recall **0.5385** (up from 0.4615) / precision **0.4828** / F1 **0.5091**.

### Pytest Warnings Investigation (4 warnings)
1. `StarletteDeprecationWarning` (`fastapi.testclient` / `httpx`): upstream FastAPI/Starlette test-client deprecation notice.
2. `FutureWarning` (`torch.jit._serialization.py`, 2 occurrences): CLIP ViT-B/32 JIT-scripted archive notice on Python 3.15.
3. `UserWarning` (`torch.nn.modules.transformer.py`): PyTorch `TransformerEncoder` nested-tensor prototype notice during eval/inference with `src_key_padding_mask`.
None of the 4 warnings indicate functional errors in project code.

### Weather/Occasion Ablation (actual, 2026-12-05)
Command:
```powershell
.\.venv\Scripts\python.exe evaluation\ablation_study.py --from-catalog --checkpoint backend\checkpoints\compatibility.pt --output evaluation\results\ablation.json
```
20-item deterministic held-out catalog fixture (`evaluation/results/ablation.json`), all scored via `transformer+context`:

| Comparison | Top-K Overlap | Top-1 Changed | Mean Score Delta |
|---|---:|---|---:|
| `weather_effect` (`24C clear` vs `5C snow`, `Casual`) | 0.0 | `true` | -0.1484 |
| `occasion_effect` (`Casual` vs `Formal`, `24C clear`) | 1.0 | `false` | +0.0333 |
| `combined_effect` (`Casual 24C clear` vs `Formal 5C snow`) | 0.0 | `true` | -0.1766 |

Polyvore FITB/CP-AUC remain **PENDING/BLOCKED** and will not be replaced by catalog pseudo-outfit numbers.
