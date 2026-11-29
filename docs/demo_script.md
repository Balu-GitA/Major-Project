# Final Demo Video Recording Script (5–7 minutes)

## 0. Setup (before recording)
- Ensure `.env` exists (OpenWeatherMap key optional; manual weather fallback available).
- Start backend: `.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`
- Start frontend: `.\.venv\Scripts\python.exe -m streamlit run web_app\app.py --server.port 8501`
- Optional: generate synthetic demo images (clearly labeled SYNTHETIC, not real clothes): `.\.venv\Scripts\python.exe training/generate_demo_wardrobe.py`

## 1. Intro (20s)
- Title: "Deep Learning-Based Personalized Fashion Recommendation and Smart Digital Wardrobe System".
- Problem: people underuse clothes they own; most recommenders push shopping. This app recommends outfits **only from the user's own wardrobe**.

## 2. Architecture (30s)
- Show `docs/architecture.md` diagram: Browser -> Streamlit -> FastAPI -> SQLite + AI models -> recommendation.
- Emphasize: no DL models in Streamlit; backend loads models once/cached.

## 3. Upload & Wardrobe (60–90s)
- Upload 5+ items across categories (Tops/Bottoms/Shoes/Outerwear/Accessories).
- Show auto-captured metadata, category (manual correction if needed), dominant color.
- Open Wardrobe page: filter by category, edit category, delete with confirmation.
- Mention duplicate detection (same image hash returns 409).

## 4. AI Components (60s)
- Explain CNN categorizer (ResNet18/MobileNetV2, fine-tuned checkpoint; no ImageNet-only claim).
- Explain CLIP ViT-B/32 embeddings (512-dim L2-normalized, stored in SQLite).
- Explain Transformer compatibility model (item projection + category embeddings + Transformer encoder + learnable cross-attention query + MLP+sigmoid).
- Show `/health` endpoint model status. Be honest: if checkpoints missing, scoring falls back to labeled heuristic.

## 5. Recommendations (60–90s)
- Go to Recommendations page. Select occasion (Casual/Formal/Party).
- Enter city for OpenWeatherMap or use manual weather fallback (clearly labeled).
- Generate recommendations. Show outfit cards, compatibility scores, explanations, and feedback (1–5).
- Emphasize: all items come from owned wardrobe; bounded candidate generation prevents explosion.

## 6. Evaluation & Integrity (30–45s)
- Show `TEST_REPORT.md`: 21 automated tests passing.
- Show evaluation scripts: FITB, CP AUC, ablation. State clearly if real Polyvore/checkpoints not available, results are **pending** (no fabricated metrics).

## 7. Close (15s)
- Repo: https://github.com/Balu-GitA/Major-Project
- Limitations/future: train on real Polyvore, deploy mobile-friendly cloud option, user personalization from feedback.
