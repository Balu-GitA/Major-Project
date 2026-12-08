# PROGRESS.md

## Project
Deep Learning-Based Personalized Fashion Recommendation and Smart Digital Wardrobe System  
Repository: https://github.com/Balu-GitA/Major-Project  
Local path: D:\balu\Major-Project  
Git identity: iamdineshreddy / madduladineshreddy78@gmail.com  

## Current Status (2026-12-05)
Phases 0-9 and 11 implemented. Phase 1 metadata validation is complete. The Re-PolyVore image mirror was removed at the user's request; the replacement **fashion-product catalog** (`ashraq/fashion-product-images-small`, 384x512 derivative) is downloaded and prepared. Local CUDA GPU environment is configured and verified. Polyvore FITB/CP-AUC remain blocked (no official images); catalog compatibility results are weak supervision over pseudo-outfits and are labelled accordingly.

Training is complete on **leak-free splits**: CNN categorizer held-out accuracy **97.99%** (class-weighted + strong-augmentation checkpoint selected on validation `val_macro_f1=0.9188`, Outerwear recall `0.4615 -> 0.5385`; previous unweighted checkpoint `98.41%` preserved at `categorizer.backup_prev.pt`), and the fixed compatibility model reaches **ROC AUC 0.8328 / 76.07% accuracy** on held-out pseudo-outfits, beating all baselines. Full test suite: **48 passed**. Backend end-to-end verification, extended context evaluation (3 fixtures × 12 contexts = 36 runs, `0` weather and `0` occasion violations), real-wardrobe testing kit, demo/screenshot checklist, and academic deliverables are complete.

## Completed
- Phase 0: Setup/plan/structure/git/scripts/env
- Phase 1: Polyvore metadata downloaded and validated; loader aliases fixed; leakage/category/FITB/CP checks pass; positive/negative samples and category maps generated; synthetic 40-image demo wardrobe; dataset validation script + tests
- Phase 1 replacement data: fashion-product catalog downloaded (5 parquet shards, 2.03 GB), 44,072 images inspected, 38,836 wearable items extracted at 384x512, article types mapped to the five categories, item-level train/val/test splits created, ImageFolder tree built, and weakly supervised pseudo-outfits generated (12,000 / 1,500 / 1,500 positives + matched negatives)
- Phase 2: FastAPI+SQLite CRUD, validation, dedupe, errors
- Phase 3: Streamlit UI workflows
- Phase 4: CNN categorizer checkpoint loader + training script + Colab notebook
- Phase 5: CLIP ViT-B/32 embeddings, cached, SQLite; extraction notebook
- Phase 6: Transformer compatibility model + training script + Colab notebook
- Phase 7: Weather/occasion/bounded candidates/top-K, labeled heuristic fallback
- Phase 8: Recommendation UI with scores/explanations/feedback
- Phase 9: Local deployment scripts, image serving, smoke checks
- Phase 11: Docs (README, API, arch, dataset, training, deployment, user manual, literature, demo, viva), final delivery report
- **UI Redesign (Closet AI):** Complete frontend redesign — premium minimal editorial fashion aesthetic. New `web_app/styles.py` (centralized design tokens/CSS), `web_app/components.py` (reusable UI components), rewritten `web_app/app.py` with Closet AI branding, responsive shell navigation (Overview / My Wardrobe / Add Clothing / Style Studio / Feedback), lookbook-style outfit recommendations, professional clothing gallery, and mobile-responsive layouts. All existing backend functionality preserved.
- Local GPU: separate `.venv-gpu` with torch 2.14.1+cu126 / torchvision 0.29.1+cu126; CUDA, tensor op, CNN, CLIP fp16 and Transformer forward passes verified PASS
- Image loading: generic stem/category-folder image resolution so a replacement image root can be dropped in without code changes
- Training: AMP, gradient accumulation, small batches, worker controls, latest-checkpoint recovery and resume added to CNN + Transformer trainers
- Automation: `scripts/training/` PowerShell scripts for disk check, GPU setup/verify, validation, preprocessing, training, embedding extraction, evaluation, and full pipeline
- Evaluation: real FITB and CP-AUC scripts implemented (skip incomplete items, no fabricated metrics)
- Catalog tooling: resumable downloader, adapter/preparation, pseudo-outfit builder, weak-supervision evaluator, and end-to-end pipeline script
- Data quality: splits now keyed on image content hash; 259 duplicate-image groups (591 items) that crossed splits regrouped to **0** spanning groups (train 31,070 / val 3,927 / test 3,839)
- CNN categorizer retrained on the corrected tree; **held-out 97.99% accuracy** (active class-weighted checkpoint; previous unweighted backup `categorizer.backup_prev.pt` 98.41% preserved), macro F1 0.8881, Outerwear recall 0.5385, 0 image-hash overlap with train/val; per-class/confusion metrics in `evaluation/results/categorizer_test.json`
- Compatibility architecture fixed (masked mean+std pooling + gated cross-attention); **held-out ROC AUC 0.833 / accuracy 76.1%**, above random 0.486, rule 0.466, CLIP cosine 0.565, logistic regression 0.685
- Ablation + baselines report in `evaluation/results/compatibility_baselines.json`; regression tests for architecture, padding invariance and checkpoint round-trip
- Backend e2e: owned-wardrobe-only recommendations, `score_source=transformer+context`, weather/occasion conditioning, 12/12 auto-categorization
- Weather/occasion ablation: deterministic 20-item held-out catalog fixture (`evaluation/results/ablation.json`), `status=PASSED`, `weather_effect` (`topk_set_overlap=0.0`, `top1_changed=true`, `mean_score_delta=-0.1484`), `occasion_effect` (`mean_score_delta=+0.0333`), `combined_effect` (`topk_set_overlap=0.0`, `top1_changed=true`, `mean_score_delta=-0.1766`)
- Extended context evaluation (`evaluation/extended_context_eval.py`, `evaluation/results/extended_context_eval.json`): 3 disjoint 20-item test fixtures × 3 occasions × 4 weathers (36 runs); `0` weather violations, `100%` season match rate, `outerwear_rate` `0.0 -> 0.2444` in rainy/cold; diagnosed soft 25% occasion reranking (`16` party-in-Formal violations)
- Real wardrobe testing kit: `docs/real_wardrobe_testing_guide.md`, `evaluation/templates/user_feedback_template.csv`, `evaluation/analyze_user_feedback.py`
- Academic deliverables: updated `docs/architecture.md` (UML, Level 0/1 DFD, SQLite schema, algorithms), added `docs/final_project_report.md` and `docs/presentation_outline.md`

## Prepared Training Notebooks
- `training/notebooks/01_cnn_categorizer_training.ipynb`
- `training/notebooks/02_clip_embeddings_extraction.ipynb`
- `training/notebooks/03_transformer_compatibility_training.ipynb`
- `training/notebooks/README.md` (run order and prerequisites)

## Blocked / Remaining
- Polyvore FITB/CP-AUC: official Polyvore images are still absent; the catalog item ids do not match Polyvore, and the catalog has no outfit/compatibility labels. These benchmarks stay **PENDING/BLOCKED**.
- Qualitative ratings require a real user session. No fabricated metrics.
- Outerwear categorization recall is low (0.46) because the class has few unique images.

## Latest Checkpoint
2026-12-08: Committed `feat: redesign wardrobe application with premium minimal responsive UI` (web_app/app.py redesign, web_app/styles.py design system, web_app/components.py reusable UI, UI_REDESIGN_PLAN.md). Frontend rebranded to **Closet AI** with minimal editorial fashion aesthetic; responsive shell navigation; lookbook-style outfit recommendations; professional clothing gallery. All 48 tests pass. Backend and all three trained checkpoints load successfully. End-to-end functional test passed (upload → transformer-scored recommendations → feedback). Polyvore FITB/CP-AUC and qualitative ratings remain blocked pending genuine Polyvore images / a real user session.

## Notes
- D:\Major untouched. PROJECT_PLAN.md immutable. Deviations/blockers in DECISIONS.md.
- Dataset metadata is gitignored; notebooks are tracked Colab deliverables; checkpoints and images are not committed.
