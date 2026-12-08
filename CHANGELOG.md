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

## [0.8.0] - 2026-12-04 - Fashion-Product Catalog Integration
### Added
- `training/download_fashion_products.py`: resumable, size-verified downloader for the 384x512 catalog shards (~2.03 GB)
- `training/prepare_fashion_products.py`: extracts real catalog images, maps article types to the five wardrobe categories, writes item metadata and an ImageFolder train/val tree
- `training/build_pseudo_outfits.py`: weakly supervised pseudo-outfits (same gender family + usage, category-identical negatives via gender/usage replacement)
- `evaluation/evaluate_pseudo_outfits.py`: scores held-out pseudo-outfits and labels results `PSEUDO_OUTFIT_WEAK_SUPERVISION`
- `scripts/training/03_prepare_fashion_products.ps1`, `09_evaluate_pseudo.ps1`, `run_fashion_products.ps1`
- `tests/test_fashion_products.py`: mapping, split determinism, negative-composition and pseudo-outfit tests
- `train_categorizer.py --unfreeze {none,last,all}` for controlled fine-tuning on 4 GB VRAM

### Changed
- `docs/dataset.md`, `docs/training_guide.md`, `evaluation/README.md`, `README.md` document the catalog, weak supervision, and blocked Polyvore benchmarks
- Training/evaluation scripts exit cleanly after writing artifacts to avoid the Windows CUDA teardown fault observed on this machine

### Dataset (actual)
- Source rows: 44,072; wearable items kept: 38,836; corrupt images: 0
- Tops 15,286 / Bottoms 2,701 / Shoes 9,209 / Outerwear 299 / Accessories 11,341
- Item-level splits: train 31,081 / val 3,831 / test 3,924
- Pseudo-outfits: 12,000 train / 1,500 val / 1,500 test positives, each with matched negatives

### Status
- Catalog checkpoints and weak-supervision metrics are recorded only after actual runs; Polyvore FITB/CP-AUC remain blocked (no official images).

## [0.9.0] - 2026-12-05 - Leak-Free Splits, Fixed Compatibility Head, Verified Metrics
### Added
- `training/regroup_splits_by_image.py`: regroups item splits by image content hash, rebuilds the ImageFolder tree, and writes `datasets/fashion_product/split_dedupe_audit.json`
- `evaluation/evaluate_categorizer.py`: held-out evaluation through the backend `Categorizer.predict` path with per-class metrics, confusion matrix and `--check-image-hashes`
- `evaluation/compatibility_baselines.py`: diagnostics, cheap baselines, trained MLP/no-cross/cross/improved-cross ablations, mask-invariance and capacity probes
- `tests/test_split_dedupe.py` and architecture/padding/checkpoint regression tests in `tests/test_models.py`

### Fixed
- **Split leakage:** splits were hashed from item id, so 259 duplicate-image groups (591 items) crossed boundaries and 64 test images matched training. Splits now hash image content; audit reports `groups_spanning_splits: 0` (train 31,070 / val 3,927 / test 3,839).
- **Compatibility architecture collapse:** a single cross-attention query with full-scale `N(0,1)` category embeddings produced a constant score (AUC 0.508). The head now uses masked mean+std pooling plus a gate-initialized cross-attention term (`mean_std_gated_cross`, `category_scale=0.1`, `category_init_std=0.02`). Held-out AUC 0.508 -> **0.833**.
- Categorizer ImageFolder target order canonicalized; checkpoints store `class_to_idx` and the backend decodes in that order.
- `recommendation_service.generate` now attempts a single checkpoint load and reports `model_loaded`/`model_error` accurately even when no candidate can be scored.
- All `scripts/training/*.ps1` resolved the repo root one level too shallow (`scripts/` instead of repo root); fixed to `../..`.
- AMP/BCE incompatibility in the baselines trainer (BCE now computed outside autocast).

### Verified (actual)
- Categorizer held-out (3,839 items): **98.41% accuracy**, macro F1 0.893, weighted F1 0.984, 0 image-hash overlap with train/val.
- Compatibility held-out pseudo-outfits: **ROC AUC 0.833 / 76.1% accuracy**, above random 0.486, rule 0.466, CLIP cosine 0.565, logistic regression 0.685; improved cross 0.800 vs legacy cross 0.501 / no-cross 0.515 / MLP 0.641 in the matched 8k ablation.
- Backend end-to-end: owned-wardrobe-only recommendations, `score_source=transformer+context`, weather/occasion conditioning, 12/12 auto-categorization.
- Weather/occasion ablation (`evaluation/ablation_study.py --from-catalog`, `evaluation/results/ablation.json`): `status=PASSED` on a 20-item held-out catalog fixture; weather/combined conditioning shifts top-K outfits (`topk_set_overlap=0.0`, `top1_changed=true`) and occasion shifts blended scores (`+0.0333`).
- Test suite: **41 passed, 4 warnings**.
- Evaluation reports committed under `evaluation/results/*.json` (datasets, images and `.pt` files remain ignored).

## [0.10.0] - 2026-12-05 - Extended Context Eval, Real-Wardrobe Kit, App Quality & Academic Deliverables
### Added
- `evaluation/extended_context_eval.py` + `evaluation/results/extended_context_eval.json`: 3 disjoint held-out fixtures × 12 contexts (36 runs) measuring overlap, ranking changes, score deltas, rule violations, and suitability.
- `docs/real_wardrobe_testing_guide.md`, `evaluation/templates/user_feedback_template.csv`, `evaluation/analyze_user_feedback.py` (+ `evaluation/results/qualitative.json` in `PENDING` state).
- `tests/test_app_quality.py`: 5 end-to-end tests for edit/delete, weather API failure fallback, heuristic vs transformer labels, owned-only enforcement, path traversal rejection, and frontend page compilation.
- Academic deliverables: `docs/final_project_report.md`, `docs/presentation_outline.md`, and UML/DFD/SQLite schema/algorithms in `docs/architecture.md`.

### Verified
- Full test suite: **46 passed, 4 warnings** (all 4 warnings investigated and documented as upstream/PyTorch notices).
## [0.10.1] - 2026-12-05 - Targeted Improvements (CNN Imbalance, Occasion Constraints, LAN Mobile)
### Added/Changed
- `training/train_categorizer.py`: added `--class-weighted`, `--balanced-sampler`, `--imbalance-power`, `--strong-aug`, `--select-by macro_f1`, `--no-resume`, and per-epoch validation `val_macro_f1`/`val_outerwear_f1` tracking.
- Promoted validation-best class-weighted + strong-aug checkpoint (`val_macro_f1 0.9188`, `val_outerwear_f1 0.6471`) to `backend/checkpoints/categorizer.pt` (preserving previous checkpoint as `categorizer.backup_prev.pt`); held-out test accuracy `97.99%`, Outerwear recall `0.5385` (up from `0.4615`).
- `backend/utils/occasion_filter.py` & `backend/config.py`: category-aware occasion constraints (`Formal` excludes `party` when compliant items exist, with graceful fallback), plus configurable `occasion_rerank_weight` (default `0.35`). Extended context eval (`36` runs): `total_occasion_rule_violations` `16 -> 0`, occasion match rates improved across all 3 occasions.
- `scripts/start.ps1` & `web_app/app.py`: added `-Lan` mode (`0.0.0.0` + LAN URL printout) and local-path image streaming so mobile browsers over Wi-Fi render wardrobe images cleanly.
- `docs/demo_and_screenshot_checklist.md` & 2 new tests in `tests/test_app_quality.py` (occasion fallback + feedback analyzer pipeline).
- Full test suite: **48 passed, 4 warnings**.

## [0.10.2] - 2026-12-08 - Fix Test Paths and Polish Streamlit UI Theme
### Fixed
- `tests/test_app_quality.py`: `test_frontend_pages_exist_and_compile` now resolves frontend files relative to the project root so it passes from any working directory.
### Changed
- `web_app/app.py`: minimal editorial theme (hero card, pill badges, metric cards), project-root `sys.path` injection, sidebar radio with compact labels, backend model pills on home page, upload preview panel, expander for item details, bordered wardrobe/recommendation cards, rank-numbered outfits with compatibility metric.
- `.streamlit/config.toml` (new): light theme (`primaryColor #334155`, `backgroundColor #F8FAFC`).
### Verified
- Full test suite: **48 passed, 4 warnings** (all upstream/PyTorch notices, documented).
- PROJECT_PLAN.md unchanged. No credentials, datasets, images, or `.pt` files in the commit.

## [0.11.0] - 2026-12-08 - Closet AI Premium Frontend Redesign
### Added
- `web_app/styles.py`: centralized design system — design tokens (neutral `#FAF9F6`/`#FFFFFF`/`#242424`/`#757575`/`#78866B` accent, `#E5E5E5` borders) and scoped editorial CSS.
- `web_app/components.py`: reusable UI components (brand wordmark, page shell, navigation items, alerts, empty states, dividers, wardrobe grid, outfit lookbook, rating control, image renderer).
- `UI_REDESIGN_PLAN.md`: full redesign plan covering design system, branding, navigation, every page, responsive breakpoints, UX improvements, frontend architecture, performance, QA, and testing.
### Changed
- `web_app/app.py`: complete rewrite rebranded to **Closet AI** ("Your wardrobe. Reimagined."). Minimal editorial fashion aesthetic — no block-by-block dashboard, no unnecessary cards/pills/badges/gradients/shadows, clothing photography as primary visual focus. Responsive shell navigation (Overview / My Wardrobe / Add Clothing / Style Studio / Feedback). Lookbook-style outfit recommendations in Style Studio. Professional responsive clothing gallery in My Wardrobe. Drag-and-drop-inspired upload in Add Clothing. Elegant feedback form. All 5 pages verified working via browser automation.
- `README.md`, `PROGRESS.md`, `TEST_REPORT.md`: updated with redesign details and corrected active-checkpoint accuracy (97.99% active class-weighted; 98.41% unweighted backup preserved).
- Test count updated to **48 passed** across README/PROGRESS/CHANGELOG.
### Preserved
- 100% of existing backend functionality: wardrobe CRUD, auto-categorization, CLIP embeddings, Transformer compatibility scoring, weather/occasion recommendations, feedback, duplicate detection, SQLite persistence, heuristic fallback, LAN mobile access.
- No retraining of models; no changes to model evaluation results; no fabricated metrics.
- All 48 existing automated tests still pass.
### Verified
- Full test suite: **48 passed, 4 warnings**.
- Browser automation: all 5 pages load without errors (Overview, My Wardrobe, Add Clothing, Style Studio, Feedback).
- End-to-end functional test: upload → transformer-scored recommendations → feedback submission/history all pass.
- Mobile responsive CSS at 768px and 480px breakpoints.
- PROJECT_PLAN.md unchanged. No credentials, datasets, images, or `.pt` files committed.

