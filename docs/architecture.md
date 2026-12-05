# System Architecture, UML, Data Flow & Database Schema

## 1. System Overview
```text
Browser (Desktop / Mobile Wi-Fi)
  -> Streamlit Frontend (web_app/app.py)          [no DL models loaded]
  -> FastAPI Backend (backend/main.py)            [loads/configures models once, lazy+cached]
      -> SQLite (backend/data/wardrobe.db)
      -> Wardrobe Images (backend/data/wardrobe_images/, served /wardrobe-images/*)
      -> CNN Categorizer (ResNet18 checkpoint, 5 classes)
      -> CLIP Embedder (ViT-B/32, 512-dim L2-normalized)
      -> Compatibility Model (Transformer + mean_std_gated_cross + MLP)
      -> Weather Service (OpenWeatherMap API or manual fallback)
  -> Recommendation Engine (owned wardrobe only)
  -> Frontend outfit cards + scores + explanations + feedback
```

## 2. UML Component & Class Diagram
```mermaid
classDiagram
    class StreamlitUI {
        +1_Upload.py
        +2_Wardrobe.py
        +3_Recommend.py
        +4_Feedback.py
        +api_client: ApiClient
    }
    class FastAPIBackend {
        +/health
        +/wardrobe/*
        +/recommendations
        +/feedback
    }
    class Categorizer {
        +predict(image_path) (str, float)
        +class_to_idx: dict
    }
    class CLIPEmbedder {
        +embed_image(image_path) ndarray[512]
    }
    class CompatibilityModel {
        +score(embeddings, categories) float
        +pooling: mean_std_gated_cross
    }
    class RecommendationService {
        +generate(occasion, city, temp, cond, top_k) dict
    }
    class WeatherService {
        +get_weather(city, temp, cond) WeatherContext
    }
    class SQLiteDB {
        +wardrobe_items
        +outfits
        +outfit_items
        +feedback
    }

    StreamlitUI --> FastAPIBackend : REST JSON / Multipart
    FastAPIBackend --> RecommendationService
    FastAPIBackend --> Categorizer
    FastAPIBackend --> CLIPEmbedder
    FastAPIBackend --> SQLiteDB
    RecommendationService --> CompatibilityModel
    RecommendationService --> WeatherService
    RecommendationService --> SQLiteDB
```

## 3. Data Flow Diagrams

### Level 0 DFD (Context Diagram)
```mermaid
flowchart LR
    User["User (Web / Mobile)"] -->|Garment Photos, Tags, Context| System["Smart Digital Wardrobe & Fashion Recommender"]
    OWM["OpenWeatherMap API (Optional)"] -->|Live Weather JSON| System
    System -->|Categorized Wardrobe, Outfit Recommendations, Explanations| User
    User -->|1-5 Outfit Ratings| System
```

### Level 1 DFD (Core Pipelines)
```mermaid
flowchart TD
    Upload["Upload Image"] --> Validate["Validate Ext, Size, PIL Verify, SHA-256 Dedupe"]
    Validate --> Color["Dominant Color + CLIP ViT-B/32 (512-d)"]
    Validate --> CNN["ResNet18 Categorizer (5 classes)"]
    Color --> DB[("SQLite wardrobe_items")]
    CNN --> DB

    Req["Recommend Request (Occasion + Weather)"] --> Weather["WeatherService (OWM or Manual Fallback)"]
    DB --> Filter["Season Filter + Bounded Candidate Generator"]
    Weather --> Filter
    Filter --> Occasion["Occasion Soft Scoring (0.25 weight)"]
    Filter --> Trans["OutfitCompatibilityModel (0.75 weight) or Labeled Heuristic"]
    Occasion --> Rank["Blend, Deduplicate, Top-K"]
    Trans --> Rank
    Rank --> OutDB[("SQLite outfits & outfit_items")]
    Rank --> Resp["Return Owned-Only Outfits + Explanations"]
```

## 4. Database Schema (`backend/database/db.py`)
```mermaid
erDiagram
    wardrobe_items {
        INTEGER id PK
        TEXT image_path
        TEXT category
        REAL confidence
        TEXT color_metadata
        TEXT formality_tag
        TEXT season_tag
        TEXT image_hash
        BLOB embedding
        TIMESTAMP created_at
    }
    outfits {
        INTEGER id PK
        TEXT occasion
        TEXT weather_context
        REAL compatibility_score
        TIMESTAMP created_at
    }
    outfit_items {
        INTEGER id PK
        INTEGER outfit_id FK
        INTEGER item_id FK
        INTEGER position
    }
    feedback {
        INTEGER id PK
        INTEGER outfit_id FK
        INTEGER rating
        TIMESTAMP created_at
    }

    outfits ||--o{ outfit_items : contains
    wardrobe_items ||--o{ outfit_items : included_in
    outfits ||--o{ feedback : receives
```

## 5. Algorithm Explanations
1. **Clothing Categorization (CNN):** Fine-tuned ResNet18 (`backend/models/categorizer.py`) trained on 5 wearable classes (`Tops`, `Bottoms`, `Shoes`, `Outerwear`, `Accessories`) with canonical `class_to_idx` stored in the checkpoint.
2. **Visual Feature Extraction (CLIP):** Frozen `ViT-B/32` (`backend/models/embedder.py`) extracts 512-dim L2-normalized embeddings, persisted as `float32` SQLite BLOBs.
3. **Outfit Compatibility (`OutfitCompatibilityModel`):** Projects 512-dim CLIP vectors to `d_model=128`, adds scaled category embeddings (`category_scale=0.1`, `init_std=0.02`), applies an input `LayerNorm` and 2-layer Transformer encoder, then pools via `mean_std_gated_cross` (concatenated masked mean + masked std + zero-initialized gated cross-attention) followed by an MLP + sigmoid score in `[0, 1]`.
4. **Context-Aware Recommendation (`recommendation_service.py`):**
   - Resolves weather via OpenWeatherMap or deterministic manual fallback (`season` in `{summer, spring, autumn, winter, all-season}`).
   - Filters owned items by season suitability and adds `Outerwear` in `autumn`/`winter`/`all-season`.
   - Generates bounded `Tops × Bottoms × Shoes (+ Outerwear/Accessories)` candidates.
   - Scores each candidate as `0.75 * transformer_score + 0.25 * occasion_score` (or `0.45 + 0.4 * occasion_score` when labeled `heuristic`), deduplicates, persists top-K, and returns explanations.

## 6. Constraints & Integrity
- No DL models loaded in the Streamlit frontend.
- Recommendations strictly use owned wardrobe items (`wardrobe_items`).
- No fabricated live weather or evaluation metrics; missing checkpoints degrade gracefully with explicit `Scoring: heuristic` labels.
