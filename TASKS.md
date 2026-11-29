# TASKS.md

## Phase 0 — Project Setup (COMPLETE)
- [x] Inspect workspace, create plan, structure, venv, deps, git, scripts, env template
- [x] Verify environment (Python 3.15.2, torch 2.15.0+cpu, streamlit 1.67.0)
- [x] Commit Phase 0 & push

## Phase 1 — Dataset Preparation (COMPLETE — dataset download pending externally)
- [x] Verify Polyvore dataset availability / download instructions (docs/dataset.md, verified sources)
- [x] Implement dataset loader (training/dataset.py) with documented JSON formats
- [x] Category mapping (training/categories.py)
- [x] Preprocessing: cleaning, splits, leakage check, positive/negative samples (training/preprocess.py)
- [x] Synthetic demo wardrobe of 40 images (training/generate_demo_wardrobe.py)
- [x] Tests: 16/16 passing incl. end-to-end synthetic preprocessing
- [ ] Commit Phase 1

## Phase 2 — Backend Foundation
- [x] FastAPI app + SQLite DB schema
- [x] Wardrobe CRUD routes
- [x] Image validation, duplicate handling, error responses
- [x] Test backend APIs independently (passing)
- [ ] Commit Phase 2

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
