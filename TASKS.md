# TASKS.md

## Phase 0 — Project Setup (COMPLETE)
- [x] Workspace, plan, structure, venv, deps, git, scripts, env, verification, commit & push

## Phase 1 — Dataset Preparation (COMPLETE — dataset download pending externally)
- [x] Verified Polyvore sources, loader, category mapping, preprocessing, leakage check, negatives, synthetic demo wardrobe, tests, commit & push

## Phase 2 — Backend Foundation (COMPLETE)
- [x] FastAPI app + SQLite DB schema + image_hash migration
- [x] Wardrobe CRUD routes with validation, duplicate detection, dominant color
- [x] Error handlers, timezone-aware timestamps
- [x] 20/20 tests passing
- [x] Commit Phase 2

## Phase 3 — Frontend Foundation (COMPLETE)
- [x] Streamlit app + robust API client with ApiError
- [x] Upload, wardrobe gallery, category filters, edit/delete with confirmation
- [x] Recommend + feedback pages (placeholder until Phase 7/8)
- [x] Commit Phase 3

## Phase 4 — CNN Clothing Categorization
- [ ] ResNet18/MobileNetV2 transfer learning
- [ ] 5-category classification + confidence
- [ ] Manual category correction
- [ ] Commit Phase 4

## Phase 5 — CLIP Image Embeddings
- [ ] CLIP ViT-B/32 integration
- [ ] Embedding extraction, normalization, SQLite storage
- [ ] Model loaded once at startup; CPU/GPU
- [ ] Commit Phase 5

## Phase 6 — Transformer Compatibility Model
- [ ] Custom Transformer + cross-attention architecture
- [ ] Training pipeline (Polyvore positives/negatives)
- [ ] Checkpoint loading for inference
- [ ] Commit Phase 6

## Phase 7 — Context-Aware Recommendation Engine
- [ ] OpenWeatherMap integration + manual fallback
- [ ] Occasion filtering (Casual/Formal/Party)
- [ ] Bounded candidate generation, top-K ranking
- [ ] Commit Phase 7

## Phase 8 — Recommendation Interface
- [ ] Polished recommendation page
- [ ] Outfit cards, scores, explanations, feedback 1–5
- [ ] Responsive (desktop/mobile)
- [ ] Commit Phase 8

## Phase 9 — Local Deployment
- [ ] setup.ps1 / start.ps1 / stop.ps1 verified end-to-end
- [ ] Health check, port config, localhost test
- [ ] Phone-over-Wi-Fi documentation
- [ ] Commit Phase 9

## Phase 10 — Evaluation and Testing
- [ ] FITB accuracy, CP AUC
- [ ] Qualitative ratings
- [ ] Ablation study
- [ ] TEST_REPORT.md
- [ ] Commit Phase 10

## Phase 11 — Final Documentation
- [ ] README, docs, user manual, training guide, deployment guide
- [ ] Viva questions, demo script
- [ ] Final Delivery Report
- [ ] Commit Phase 11 & push
