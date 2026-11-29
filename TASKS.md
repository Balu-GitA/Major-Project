# TASKS.md

## Phase 0 — Project Setup (COMPLETE)
- [x] Inspect workspace (done: D:\balu\Major-Project created)
- [x] Create and freeze PROJECT_PLAN.md (done)
- [x] Initialize project structure (done)
- [x] Configure Python virtual environment (done)
- [x] Install necessary dependencies (done: backend + frontend)
- [x] Configure Git (identity + remote) (done locally)
- [x] Create environment variable template (.env.example) (done)
- [x] Create Windows setup/start/stop scripts (done)
- [x] Verify development environment (Python, deps, torch availability) (done)
- [x] Commit Phase 0

## Phase 1 — Dataset Preparation
- [ ] Verify Polyvore dataset availability / download instructions
- [ ] Prepare dataset structure, splits, positive/negative samples
- [ ] Prepare demo wardrobe 30–50 images
- [ ] Commit Phase 1

## Phase 2 — Backend Foundation
- [x] FastAPI app + SQLite DB schema
- [x] Wardrobe CRUD routes
- [x] Image validation, duplicate handling, error responses
- [x] Test backend APIs independently (10/10 tests pass)
- [ ] Commit Phase 2 (code written; committing with Phase 0 baseline)

## Phase 3 — Frontend Foundation
- [ ] Streamlit app + API client
- [ ] Upload, wardrobe gallery, recommend, feedback pages
- [ ] Upload→storage→display workflow verified
- [ ] Commit Phase 3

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
- [ ] setup.ps1 / start.ps1 / stop.ps1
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
