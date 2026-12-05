# TASKS.md

## Phase 0 — Project Setup (COMPLETE)
- [x] Workspace, plan, structure, venv, deps, git, scripts, env, verification, commit & push

## Phase 1 — Dataset Preparation (COMPLETE)
- [x] Verified Polyvore sources and license; download instructions in `docs/dataset.md`
- [x] Downloaded official metadata/splits into `datasets/polyvore/` (gitignored)
- [x] Loader accepts actual archive filenames (`fill_in_blank_test.json`, `fashion_compatibility_prediction.txt`) and README aliases
- [x] Category mapping (`category_id.txt`, 5 wearable classes, Other/Skip) validated
- [x] Split/item leakage checks pass (0 duplicate item IDs / set IDs)
- [x] FITB (3,076) and CP (7,076) files parsed; 1-based blank positions validated
- [x] Positive/negative samples generated with per-item category maps; `compatibility_val.jsonl` now produced
- [x] Synthetic 40-image demo wardrobe (30–50 criterion) generated
- [x] `training/validate_dataset.py` + tests added; image check reports SKIPPED (no `images/` dir)
- [x] Replacement catalog integrated: resumable download, 384x512 extraction, category mapping, item-level splits, ImageFolder tree, pseudo-outfits, tests
- [x] Commit/push

## Phase 2 — Backend Foundation (COMPLETE)
- [x] FastAPI app + SQLite schema/migration, CRUD, validation, dedupe, error handlers, tests

## Phase 3 — Frontend Foundation (COMPLETE)
- [x] Streamlit app + API client + upload/wardrobe/recommend/feedback pages

## Phase 4 — CNN Clothing Categorization (COMPLETE — trained checkpoint)
- [x] ResNet18/MobileNetV2 checkpoint loader + predict + confidence
- [x] Training script `training/train_categorizer.py`
- [x] Colab notebook `training/notebooks/01_cnn_categorizer_training.ipynb`
- [x] Manual category correction supported in UI/API
- [x] Fixed ImageFolder alphabetical class order; targets remapped to deployment order and checkpoint stores `class_to_idx` (2026-12-05)
- [x] Held-out evaluation through backend inference path: **98.41% accuracy**, macro F1 0.893, 0 image-hash overlap with train/val (`evaluation/results/categorizer_test.json`)

## Phase 5 — CLIP Image Embeddings (COMPLETE)
- [x] CLIP ViT-B/32 integration, 512-dim L2-normalized embedding, SQLite BLOB
- [x] Loaded once/cached; extraction script
- [x] Colab notebook `training/notebooks/02_clip_embeddings_extraction.ipynb`

## Phase 6 — Transformer Compatibility Model (COMPLETE — weak-supervision checkpoint)
- [x] Transformer encoder + scaled category embeddings + masked mean+std pooling + gated cross-attention + MLP+sigmoid
- [x] Training script; checkpoint inference loader; config stored in checkpoint
- [x] Colab notebook `training/notebooks/03_transformer_compatibility_training.ipynb`
- [x] Fixed architecture collapse (constant-score cross-attention-only head); val AUC 0.51 -> 0.83 under identical data
- [x] Catalog pseudo-outfit checkpoint retrained on leak-free splits; held-out test ROC AUC 0.833 / accuracy 76.1% (weak supervision)

## Phase 7 — Context-Aware Recommendation Engine (COMPLETE)
- [x] OpenWeatherMap + manual fallback (no fabricated live weather)
- [x] Occasion filtering, bounded candidates, top-K, dedupe, feedback persistence
- [x] Heuristic fallback clearly labeled when checkpoint/embeddings missing

## Phase 8 — Recommendation Interface (COMPLETE for current scope)
- [x] Occasion/city/manual weather inputs, recommendation cards, scores, explanations, feedback
- [x] Image URLs served by backend and rendered in UI
- [x] Commit/push

## Phase 9 — Local Deployment (COMPLETE for local scope)
- [x] setup/start/stop scripts present
- [x] Backend smoke checks via TestClient; run instructions documented
- [x] Phone-over-Wi-Fi documented (no firewall changes without approval)
- [x] Commit/push

## Phase 10 - Evaluation and Testing (IN PROGRESS - catalog; Polyvore benchmark BLOCKED)
- [x] CUDA GPU environment configured and verified for CNN/CLIP/Transformer
- [x] Real FITB and CP-AUC evaluation scripts implemented
- [x] Generic stem/category-folder image resolution so a replacement dataset can be used without code changes
- [x] Replacement fashion-product catalog downloaded and validated (38,836 wearable images; 0 corrupt; item-level splits)
- [x] Weakly supervised pseudo-outfits generated (12,000 train / 1,500 val / 1,500 test positives + matched negatives)
- [x] Split leakage fixed: content-hash split assignment; 259 duplicate-image groups crossing splits -> 0 (`datasets/fashion_product/split_dedupe_audit.json`)
- [x] Trained categorizer checkpoint placed in `backend/checkpoints/` (retrained on leak-free tree)
- [x] CLIP embeddings extracted for catalog items
- [x] Compatibility checkpoint trained on pseudo-outfits (fixed architecture; held-out AUC 0.833)
- [x] Pseudo-outfit weak-supervision metrics (real run, labelled `PSEUDO_OUTFIT_WEAK_SUPERVISION`)
- [x] Task 3 baselines on identical splits: random, rule, CLIP cosine, logistic regression, MLP, transformer no-cross, transformer cross, improved cross (`evaluation/results/compatibility_baselines.json`)
- [x] Backend end-to-end verification (owned-wardrobe-only, transformer scoring, weather/occasion, auto-categorization)
- [ ] FITB accuracy (real Polyvore run - BLOCKED: no official images)
- [ ] CP AUC (real Polyvore run - BLOCKED: no official images)
- [ ] Qualitative ratings (requires real user session)
- [x] Weather/occasion on-off ablation (`evaluation/ablation_study.py --from-catalog`, `evaluation/results/ablation.json`)
- [x] TEST_REPORT.md documents actual automated tests, held-out metrics, ablation and backend checks
- [x] Commit Phase 10 (catalog + ablation complete; Polyvore FITB/CP-AUC remain blocked)

## Phase 11 — Final Documentation (COMPLETE for current state)
- [x] README, architecture/API/dataset/training/deployment/user manual/literature review
- [x] Viva questions, demo script
- [x] Final Delivery Report
- [x] Colab notebook README
- [x] Commit & push
