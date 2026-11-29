# Architecture

## System Overview

Browser → Streamlit Frontend → FastAPI Backend → AI Models and SQLite Database → Recommendation Engine → Frontend Results

## Components

- **Streamlit Frontend** (`web_app/`): lightweight UI; no DL models loaded here.
- **FastAPI Backend** (`backend/main.py`): REST API, loads models once at startup.
- **SQLite Database** (`backend/database/db.py`): wardrobe items, embeddings, outfits, feedback.
- **CNN Categorizer** (`backend/models/categorizer.py`): ResNet18/MobileNetV2, 5 categories.
- **CLIP Embedder** (`backend/models/embedder.py`): ViT-B/32, normalized 512-dim embeddings.
- **Compatibility Model** (`backend/models/compatibility.py`): Transformer + cross-attention + MLP head.
- **Weather Service** (`backend/utils/weather.py`): OpenWeatherMap + manual fallback.
- **Recommendation Service** (`backend/services/recommendation_service.py`): candidate gen, filtering, scoring, top-K.

## Data Flow

See PROJECT_PLAN.md §12 and §14 (Mermaid sequence diagrams).
