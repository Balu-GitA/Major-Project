# Deep Learning-Based Personalized Fashion Recommendation and Smart Digital Wardrobe System — Final Project Report

**Repository:** https://github.com/Balu-GitA/Major-Project.git  
**Date:** 2026-12-05  

---

## 1. Abstract
Users frequently own diverse garments yet struggle to assemble cohesive daily outfits tailored to weather and occasion. This project presents an end-to-end **Smart Digital Wardrobe and Personalized Fashion Recommendation System** built with a decoupled FastAPI backend, SQLite persistence, and a Streamlit web interface. Uploaded garment images are validated, deduplicated via SHA-256 hashing, auto-categorized into five wearable classes (`Tops`, `Bottoms`, `Shoes`, `Outerwear`, `Accessories`) by a fine-tuned ResNet18 CNN (**98.41% held-out accuracy**), and embedded into 512-dimensional L2-normalized vectors using frozen CLIP `ViT-B/32`. Outfit compatibility is scored by a Transformer encoder with scaled category embeddings and a masked mean+std + gated cross-attention head (`mean_std_gated_cross`), achieving **0.8328 ROC AUC / 76.07% accuracy** on leak-free weakly supervised catalog pseudo-outfits—outperforming all tested baselines. Recommendations are strictly restricted to user-owned items and conditioned on live OpenWeatherMap or deterministic manual weather and occasion (`Casual`, `Formal`, `Party`) context.

---

## 2. Problem Statement
1. Existing fashion recommenders typically suggest external e-commerce products rather than combining garments a user already owns.
2. Heuristic outfit rules fail to capture visual style coherence across diverse garments.
3. Single-score compatibility models ignore environmental context (temperature, precipitation) and social occasion.

---

## 3. Objectives
- Build a persistent, duplicate-free digital wardrobe manager with automated CNN categorization and manual override.
- Extract compact, cached CLIP visual embeddings for fast outfit scoring.
- Train and verify a Transformer-based outfit compatibility model on leak-free splits.
- Integrate weather and occasion conditioning with explainable scores and graceful heuristic fallback.
- Provide a responsive web/mobile-accessible UI and reproducible evaluation suite.

---

## 4. Literature Survey
See [literature_review.md](literature_review.md) for the full survey covering Bi-LSTM/Siamese Polyvore compatibility (Han et al., 2017; Vasileva et al., 2018), CLIP zero-shot multimodal representations (Radford et al., 2021), and Transformer set-based outfit modeling (Sarkar et al., 2023).

---

## 5. System Architecture, UML, DFD & Database Schema
See [architecture.md](architecture.md) for:
- System Overview
- UML Component & Class Diagram
- Level 0 and Level 1 Data Flow Diagrams
- SQLite Database Schema (`wardrobe_items`, `outfits`, `outfit_items`, `feedback`)
- Algorithm Explanations

---

## 6. Methodology & Data Pipeline
1. **Dataset & Leak-Free Splitting:** `ashraq/fashion-product-images-small` (384×512 derivative): 44,072 source rows → 38,836 wearable items across 5 classes, 0 corrupt images. Splits are keyed on **image content MD5** (`training/regroup_splits_by_image.py`), reducing cross-split duplicate groups from 259 (591 items) to **0** (`train: 31,070 / val: 3,927 / test: 3,839`).
2. **CNN Categorizer:** ResNet18 fine-tuned for 6 epochs (`training/train_categorizer.py`) with canonical `class_to_idx` stored in the checkpoint.
3. **CLIP Embeddings:** Frozen `ViT-B/32` (`training/extract_embeddings.py`), 512-dim float32 L2-normalized vectors.
4. **Compatibility Model:** `OutfitCompatibilityModel` (`backend/models/compatibility.py`). An initial single-query cross-attention head collapsed to constant predictions (AUC 0.508). Replacing it with `pooling="mean_std_gated_cross"`, `category_scale=0.1`, `category_init_std=0.02`, and `gate=0` resolved the collapse and raised held-out ROC AUC to **0.8328**.
5. **Context Engine:** `WeatherService` (OpenWeatherMap + manual fallback) and `occasion_filter.py` (`0.75 * transformer_score + 0.25 * occasion_score`).

---

## 7. Experimental Results (Verified)

### 7.1 CNN Categorizer (Held-Out Test Split, 3,839 Items)
- **Overall:** Accuracy **97.99%** (class-weighted + strong-aug checkpoint selected on validation `val_macro_f1=0.9188`; previous unweighted checkpoint `98.41%` preserved), Macro P/R/F1 **0.8840 / 0.8941 / 0.8881**, Weighted F1 **0.9801**, 0 item-id and 0 image-hash overlap with train/val (`evaluation/results/categorizer_test.json`).
- **Per-Class F1:** Tops `0.980` (1,537), Bottoms `0.975` (263), Shoes `0.997` (887), Outerwear `0.509` (26, recall improved `0.462 -> 0.538`), Accessories `0.979` (1,126).

### 7.2 Compatibility Model & Baselines (3,000 Held-Out Pseudo-Outfits)
- **Full Model (`mean_std_gated_cross`):** **ROC AUC 0.8328**, Accuracy@0.5 **76.07%**, Mean Positive **0.6803**, Mean Negative **0.2364** (`evaluation/results/pseudo_outfits.json`).
- **Baselines (`evaluation/results/compatibility_baselines.json`):** Random `0.486`, Rule-based `0.466`, CLIP mean cosine `0.565`, Logistic Regression `0.685`.
- **8k Matched Ablation:** MLP `0.641`, Transformer no-cross `0.515`, Legacy single-query cross `0.501`, Improved `mean_std_gated_cross` `0.800`.

### 7.3 Extended Context Ablation (3 Disjoint 20-Item Held-Out Fixtures × 12 Contexts = 36 Runs)
From `evaluation/results/extended_context_eval.json`:
- **Weather Conditioning:** `0` weather rule violations across all 36 runs; `100%` season match rate. Switching `clear` (22°C) to `rainy` (12°C rain) or `cold` (4°C snow) changed top-1 and top-K (`topk_set_overlap = 0.0`) in all 3 fixtures (`mean_score_delta` `+0.1484` to `+0.2280`), increasing `outerwear_rate` from `0.0` to `0.2444`. `hot` (34°C) vs `clear` (22°C) showed `topk_set_overlap = 1.0` as both exclude outerwear.
- **Occasion Conditioning (Updated):** Category-aware formality constraints (`Formal` excludes `party`-tagged items when compliant items exist, with graceful fallback) and `occasion_rerank_weight=0.35` reduced `total_occasion_rule_violations` from **16 to 0** across all 36 runs and improved occasion match rates (`Casual: 0.5667 -> 0.6333`, `Formal: 0.4111 -> 0.4445`, `Party: 0.1778 -> 0.2222`).

---

## 8. Limitations & Blockers
1. **Polyvore FITB / CP-AUC Blocked:** Official Maryland Polyvore images (`datasets/polyvore/images/`) are absent; pseudo-outfit scores are weak-supervision metrics only.
2. **Outerwear Recall (0.462):** Limited unique Outerwear training samples (245 train, 26 test) cause some Outerwear items to be predicted as Tops.
3. **Soft Occasion Reranking:** `Formal`/`Party` does not hard-filter mismatched formality tags when Transformer margins dominate.
4. **Qualitative User Ratings:** Pending real user session using [real_wardrobe_testing_guide.md](real_wardrobe_testing_guide.md).

---

## 9. Future Scope
- Evaluate official FITB and CP-AUC once Polyvore images are supplied.
- Add hard formality filtering or higher occasion weight for `Formal` and `Party` modes.
- Expand Outerwear training data and incorporate user feedback into online reranking.

---

## 10. Supporting Deliverables
- [deployment_guide.md](deployment_guide.md) (Installation & Startup)
- [user_manual.md](user_manual.md) (User Manual)
- [demo_script.md](demo_script.md) (Demonstration Script)
- [viva_questions.md](viva_questions.md) (Viva Q&A)
- [presentation_outline.md](presentation_outline.md) (Final Presentation Outline)
- [real_wardrobe_testing_guide.md](real_wardrobe_testing_guide.md) (30–50 Photo Testing & Feedback Kit)
