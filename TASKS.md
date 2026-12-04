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
- [x] Commit/push

## Phase 2 — Backend Foundation (COMPLETE)
- [x] FastAPI app + SQLite schema/migration, CRUD, validation, dedupe, error handlers, tests

## Phase 3 — Frontend Foundation (COMPLETE)
- [x] Streamlit app + API client + upload/wardrobe/recommend/feedback pages

## Phase 4 — CNN Clothing Categorization (COMPLETE - code/notebook; checkpoint pending)
- [x] ResNet18/MobileNetV2 checkpoint loader + predict + confidence
- [x] Training script `training/train_categorizer.py`
- [x] Colab notebook `training/notebooks/01_cnn_categorizer_training.ipynb`
- [x] Manual category correction supported in UI/API

## Phase 5 — CLIP Image Embeddings (COMPLETE)
- [x] CLIP ViT-B/32 integration, 512-dim L2-normalized embedding, SQLite BLOB
- [x] Loaded once/cached; extraction script
- [x] Colab notebook `training/notebooks/02_clip_embeddings_extraction.ipynb`

## Phase 6 — Transformer Compatibility Model (COMPLETE - code/notebook; checkpoint pending)
- [x] Transformer encoder + category embeddings + learnable cross-attention query + MLP+sigmoid
- [x] Training script; checkpoint inference loader
- [x] Colab notebook `training/notebooks/03_transformer_compatibility_training.ipynb`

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

## Phase 10 — Evaluation and Testing (BLOCKED — awaiting replacement dataset)
- [x] CUDA GPU environment configured and verified for CNN/CLIP/Transformer
- [x] Real FITB and CP-AUC evaluation scripts implemented
- [x] Generic stem/category-folder image resolution so a replacement dataset can be used without code changes
- [ ] Replacement image dataset supplied by the user and validated
- [ ] Trained categorizer/compatibility checkpoints placed in `backend/checkpoints/`
- [ ] CLIP embeddings extracted for available items
- [ ] FITB accuracy (real run)
- [ ] CP AUC (real run)
- [ ] Qualitative ratings (requires real user session)
- [ ] Ablation study (requires fixed wardrobe fixture)
- [x] TEST_REPORT.md documents actual automated tests and GPU verification
- [ ] Commit Phase 10 when real results available

## Phase 11 — Final Documentation (COMPLETE for current state)
- [x] README, architecture/API/dataset/training/deployment/user manual/literature review
- [x] Viva questions, demo script
- [x] Final Delivery Report
- [x] Colab notebook README
- [x] Commit & push
