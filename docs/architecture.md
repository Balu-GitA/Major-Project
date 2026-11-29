# Architecture

## System Overview
```text
Browser
  -> Streamlit Frontend (web_app/app.py)          [no DL models loaded]
  -> FastAPI Backend (backend/main.py)            [loads/configures models once, lazy+cached]
      -> SQLite (backend/data/wardrobe.db)
      -> Wardrobe Images (backend/data/wardrobe_images/, served /wardrobe-images/*)
      -> CNN Categorizer (ResNet18/MobileNetV2 checkpoint)  [optional]
      -> CLIP Embedder (ViT-B/32, 512-dim)                 [optional runtime]
      -> Compatibility (Transformer + cross-attn + MLP)    [optional checkpoint]
      -> Weather (OpenWeatherMap or manual fallback)
  -> Recommendation Engine (owned wardrobe only)
  -> Frontend outfit cards + scores + explanations + feedback
```

## Components
- **Frontend**: `web_app/app.py`, `web_app/api_client.py` — UI only, calls backend REST.
- **Backend**: `backend/main.py`, `backend/routes/*`, `backend/services/*`.
- **DB**: `backend/database/db.py` — items, embeddings (BLOB), outfits, feedback.
- **Models**: `backend/models/categorizer.py`, `embedder.py`, `compatibility.py`.
- **Context**: `backend/utils/weather.py`, `occasion_filter.py`.

## Key Flows
1. **Upload**: image -> validate/hash/dedupe -> save -> dominant color -> CLIP embedding -> optional categorizer prediction -> SQLite.
2. **Recommend**: occasion+weather -> filter wardrobe by season/formality -> bounded candidate generation -> score (Transformer if checkpoint+embeddings else labeled heuristic) -> dedupe/top-K -> persist outfit -> return explanations.
3. **Feedback**: rating 1–5 stored against `outfit_id`.

## Constraints / Integrity
- No DL models in frontend. No external product recommendations.
- No fabricated live weather or evaluation metrics.
- Missing checkpoints degrade gracefully with explicit status/labels.
