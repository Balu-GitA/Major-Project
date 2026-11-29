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

## Phase 5 — CLIP Image Embeddings (COMPLETE)
- [x] CLIP ViT-B/32 integration, 512-dim L2-normalized embedding, SQLite BLOB
- [x] Loaded once/cached; extraction script

## Phase 6 — Transformer Compatibility Model (COMPLETE - code/training; checkpoint pending)
- [x] Transformer encoder + category embeddings + learnable cross-attention query + MLP+sigmoid
- [x] Training script; checkpoint inference loader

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

## Phase 10 — Evaluation and Testing (BLOCKED externally)
- [ ] FITB accuracy (requires Polyvore + checkpoints)
- [ ] CP AUC
- [ ] Qualitative ratings
- [ ] Ablation study
- [x] TEST_REPORT.md documents actual automated tests and pending evaluation/blockers
- [ ] Commit Phase 10 when real results available

## Phase 11 — Final Documentation (COMPLETE for current state)
- [x] README, architecture/API/dataset/training/deployment/user manual/literature review
- [x] Viva questions, demo script
- [x] Final Delivery Report
- [x] Commit & push