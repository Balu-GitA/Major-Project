# Final Delivery Report

## Project
Deep Learning-Based Personalized Fashion Recommendation and Smart Digital Wardrobe System  
Repository: https://github.com/Balu-GitA/Major-Project  
Branch: `main`  
Local path: `D:\balu\Major-Project`  
Date: 2026-12-05

## What was delivered
- **Phase 0-3**: Project plan (immutable), tracking files, git setup, venv/deps, FastAPI backend, SQLite DB, Streamlit frontend, wardrobe CRUD/upload/validation/dedupe.
- **Phase 4**: CNN categorizer (ResNet18/MobileNetV2) with checkpoint-only loading, canonical `class_to_idx` decoding, and a training script. No ImageNet-only wardrobe predictions.
- **Phase 5**: CLIP ViT-B/32 embedder, L2-normalized 512-dim embeddings, cached and stored in SQLite BLOB; extraction script.
- **Phase 6**: Transformer compatibility model with a **corrected head** (masked mean+std pooling + gated cross-attention + MLP+sigmoid), checkpoint inference loader, and training script.
- **Phase 7**: Context-aware recommendation engine — owned wardrobe only, bounded candidates, OpenWeatherMap/manual fallback (no fabricated live weather), occasion filter, top-K, dedupe, explanations, feedback persistence. Labeled heuristic fallback when checkpoint/embeddings are unavailable.
- **Phase 8-9**: Streamlit recommendation UI, backend static image serving (`/wardrobe-images`), smoke checks, setup/start/stop scripts, deployment/user docs.
- **Phase 1 replacement data**: the fashion-product catalog (384x512 derivative) is downloaded and prepared — 38,836 wearable images, 0 corrupt, mapped to five categories, with **content-hash, leak-free** train/val/test splits and weakly supervised pseudo-outfits.
- **Phase 10**: Real evaluation on the catalog: held-out categorizer accuracy, held-out pseudo-outfit compatibility with baselines/ablation, backend end-to-end checks. Polyvore FITB/CP-AUC remain blocked (no official images / matching ids).
- **Phase 11**: Docs updated — README, architecture, API, dataset, training, deployment, user manual, literature review, demo script, viva questions, test report, evaluation guide.

## Actual verification (2026-12-05)
- Automated tests: **48 passed, 4 warnings** (`.\.venv\Scripts\python.exe -m pytest -q`).
- CNN categorizer held-out (3,839 items, class-weighted + strong-aug checkpoint selected on validation `val_macro_f1=0.9188`): **97.99% accuracy**, macro F1 **0.8881**, weighted F1 **0.9801**, Outerwear recall **0.5385** (up from 0.4615), **0** item-id and **0** exact image-hash overlap with train/val. Previous unweighted checkpoint (`98.41%`) preserved at `categorizer.backup_prev.pt`.
- Extended context evaluation (36 runs): `0` weather violations, `0` occasion violations (down from 16), `100%` season match rate.
- Compatibility (weak-supervision pseudo-outfits): held-out **ROC AUC 0.833 / accuracy 76.1%**, above random 0.486, rule 0.466, CLIP cosine 0.565, logistic regression 0.685. Matched 8k ablation: MLP 0.641, transformer no-cross 0.515, legacy cross 0.501, improved cross 0.800.
- Split leakage audit: **0** image groups span splits (was 259 groups / 591 items; 64 test images had matched training images).
- Backend end-to-end: `/health` OK; uploads store CLIP embeddings; owned-wardrobe-only recommendations with `score_source=transformer+context`; weather/occasion conditioning (Casual/Clear/22C and Formal/Rain/3C); 12/12 auto-categorization on fresh test images.
- Reports: `evaluation/results/categorizer_test.json`, `compatibility_baselines.json`, `pseudo_outfits.json`, `datasets/fashion_product/split_dedupe_audit.json`.

## Blockers / pending (external/user action)
1. **Polyvore FITB / CP-AUC remain BLOCKED**: official Polyvore images are absent and the replacement catalog has no outfit labels or matching item ids. These benchmarks are not replaced by pseudo-outfit numbers.
2. **Qualitative user ratings** require a real user session using `docs/real_wardrobe_testing_guide.md` and `evaluation/analyze_user_feedback.py`. Weather/occasion ablation is now completed (`evaluation/results/ablation.json`, `evaluation/results/extended_context_eval.json`).
3. Checkpoints are gitignored runtime artifacts; train locally with the documented commands/notebooks before running model-based evaluation.

## How to run
```powershell
cd D:\balu\Major-Project
.\scripts\setup.ps1  # first time
Copy-Item .env.example .env  # optional: set OPENWEATHERMAP_API_KEY
.\scripts\start.ps1
# Backend: http://127.0.0.1:8000/docs  Frontend: http://127.0.0.1:8501
```

## Demo
Follow `docs/demo_script.md`. Pseudo-outfit scores must be described as weak-supervision data, never as Polyvore benchmark results.

## Integrity
- `PROJECT_PLAN.md` unchanged/immutable.
- No secrets committed; `.env`, DB, datasets, images, checkpoints, venv are gitignored. Only small JSON metric reports under `evaluation/results/` are tracked.
- No fabricated datasets, weather, or evaluation metrics. Deviations/blockers recorded in `DECISIONS.md`.
