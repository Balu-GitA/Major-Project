# TASKS.md

## Phase 0 — Project Setup (COMPLETE)
- [x] Workspace, plan, structure, venv, deps, git, scripts, env, verification, commit & push

## Phase 1 — Dataset Preparation (COMPLETE — external download pending)
- [x] Verified Polyvore sources, loader, mapping, preprocessing, leakage checks, negatives, synthetic demo wardrobe, tests

## Phase 2 — Backend Foundation (COMPLETE)
- [x] FastAPI app + SQLite schema/migration, CRUD, validation, dedupe, error handlers, tests

## Phase 3 — Frontend Foundation (COMPLETE)
- [x] Streamlit app + API client + upload/wardrobe/recommend/feedback pages

## Phase 4 — CNN Clothing Categorization (COMPLETE - code/training; checkpoint pending)
- [x] ResNet18/MobileNetV2 checkpoint loader + predict + confidence
- [x] Training script `training/train_categorizer.py`
- [x] Manual category correction supported in UI/API
- [x] No ImageNet-only predictions presented as wardrobe classification

## Phase 5 — CLIP Image Embeddings (COMPLETE - runtime; best-effort)
- [x] CLIP ViT-B/32 integration, L2-normalized 512-dim embedding
- [x] Stored in SQLite BLOB; loaded once/cached
- [x] Extraction script `training/extract_embeddings.py`
- [x] CPU supported (CUDA optional)

## Phase 6 — Transformer Compatibility Model (COMPLETE - code/training; checkpoint pending)
- [x] Transformer encoder + category embeddings + learnable cross-attention query + MLP+sigmoid
- [x] Training script `training/train_compatibility.py`
- [x] Checkpoint loader for inference; no training during API requests

## Phase 7 — Context-Aware Recommendation Engine (COMPLETE - with labeled fallback)
- [x] OpenWeatherMap integration + manual fallback (never fabricates live weather)
- [x] Occasion filtering (Casual/Formal/Party)
- [x] Bounded candidate generation from owned wardrobe items only
- [x] Top-K ranking, dedupe, feedback persistence
- [x] Heuristic fallback clearly labeled when checkpoint/embeddings missing

## Phase 8 — Recommendation Interface (IN PROGRESS)
- [x] Occasion/city/manual weather inputs, recommendation cards, scores, explanations, feedback
- [ ] Responsive polish + image rendering from backend file paths across OS contexts
- [ ] Commit Phase 8

## Phase 9 — Local Deployment
- [x] setup/start/stop scripts present
- [ ] End-to-end localhost smoke test (backend+frontend)
- [ ] Phone-over-Wi-Fi documentation
- [ ] Commit Phase 9

## Phase 10 — Evaluation and Testing (BLOCKED externally)
- [ ] FITB accuracy (requires Polyvore + checkpoints)
- [ ] CP AUC
- [ ] Qualitative ratings
- [ ] Ablation study
- [ ] TEST_REPORT.md with actual results or explicit pending instructions
- [ ] Commit Phase 10

## Phase 11 — Final Documentation
- [ ] README, docs, user manual, training guide, deployment guide
- [ ] Viva questions, demo script
- [ ] Final Delivery Report
- [ ] Commit Phase 11 & push
