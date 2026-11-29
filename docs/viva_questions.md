# Viva Preparation Questions (with short answers)

## Project & Architecture
1. **What problem does your project solve?** It helps users style clothes they already own by recommending compatible outfits from their personal wardrobe, considering weather and occasion.
2. **Why separate frontend and backend?** Streamlit stays lightweight; FastAPI handles validation, DB, and AI inference. DL models are not loaded in Streamlit.
3. **Why SQLite?** Simple, local, file-based persistence suitable for a single-user academic prototype; stores metadata and embedding BLOBs.
4. **How do you prevent duplicate uploads?** Compute SHA-256 hash of image bytes; if hash exists, return 409 conflict.

## AI / ML
5. **Why not use ImageNet directly for wardrobe categories?** ImageNet classes don't map cleanly to Tops/Bottoms/Shoes/Outerwear/Accessories; we require a fine-tuned checkpoint for categorization.
6. **Why CLIP ViT-B/32?** Strong pretrained visual-semantic embeddings; frozen encoder gives 512-dim normalized vectors useful for similarity/compatibility.
7. **Explain the compatibility model.** CLIP item embeddings projected to d_model + learnable category embeddings -> Transformer encoder (self-attention, variable length, mask) -> learnable cross-attention query aggregates outfit representation -> MLP + sigmoid score.
8. **What is the cross-attention query?** A learnable vector that attends over encoded item tokens to produce a single outfit-level representation.
9. **Loss function?** Binary cross-entropy (or focal loss) on positive/negative outfit pairs.
10. **How are negative samples generated?** Replace one item with same-category item from another outfit, or mix items across outfits; label 0.

## Context & Recommendation
11. **How is weather used?** OpenWeatherMap gives temp/condition; mapped to season/suitability. If unavailable, manual fallback is clearly labeled; no fabricated live weather.
12. **How is occasion used?** Casual/Formal/Party rules adjust/filter candidates using formality tags and occasion compatibility scores.
13. **How do you avoid combinatorial explosion?** Bounded candidate generation (caps per category, max candidates) before scoring.
14. **Do you recommend new products?** No. Only items present in the user's wardrobe DB.

## Evaluation & Integrity
15. **What is FITB?** Fill-In-The-Blank: remove one item from outfit, score 4 candidates; correct if true item ranks highest.
16. **What is CP AUC?** ROC-AUC over compatibility scores for compatible vs incompatible outfits.
17. **What if you have no real results?** Report as pending with exact commands; never fabricate accuracy/AUC/ratings.
18. **What ablation did you plan?** With vs without weather/occasion conditioning.

## Security & Limitations
19. **What about privacy?** Wardrobe images/DB kept local by default; .env/secrets/checkpoints gitignored.
20. **Limitations?** CPU-only local training slow; needs real Polyvore download and trained checkpoints for real metrics; heuristic fallback used when checkpoints missing.
