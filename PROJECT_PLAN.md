# PROJECT_PLAN.md

**Project Title:** Deep Learning-Based Personalized Fashion Recommendation and Smart Digital Wardrobe System  
**Application Type:** Own-Wardrobe Outfit Recommendation Web Application  
**GitHub Repository:** https://github.com/Balu-GitA/Major-Project  
**Git Commit Identity:** `iamdineshreddy` / `madduladineshreddy78@gmail.com`  
**Status:** IMMUTABLE (read-only after initial creation)  
**Version:** 1.0  
**Date:** 2026-11-29  

> **Note:** This file is the permanent project blueprint. Per project rules, it must never be modified, rewritten, appended, deleted, renamed, or regenerated after creation. Implementation deviations are recorded separately in `DECISIONS.md`.

---

## 1. Project Overview

A lightweight, research-oriented web application that lets users upload photographs of clothing items they already own and receive personalized outfit recommendations generated exclusively from the user's existing wardrobe. The system combines CNN-based clothing categorization, CLIP image embeddings, and a Transformer-based compatibility model with weather and occasion conditioning to score and rank valid outfit combinations.

**Core constraint:** Recommendations must only contain items the user owns. No external shopping products are ever recommended.

---

## 2. Abstract

Personal fashion styling is time-consuming and many users under-utilize their existing wardrobe. Existing recommendation systems either (a) suggest new products for purchase (e-commerce), or (b) require exhaustive manual tagging of every item. This project addresses both gaps by building a "smart digital wardrobe" that automatically categorizes uploaded clothing images via transfer learning (ResNet18/MobileNetV2), extracts style embeddings via a frozen CLIP ViT-B/32 encoder, and scores multi-item outfit compatibility using a custom Transformer encoder with learnable cross-attention and an MLP scoring head. Contextual signals (live weather via OpenWeatherMap API and user-selected occasion) filter and re-rank candidates. The full stack is Streamlit (frontend) → FastAPI (backend) → SQLite (persistence) → PyTorch models, containerized for local Windows execution. Evaluation uses the Polyvore Outfits dataset (FitB accuracy, CP AUC) plus qualitative user ratings, with ablation studies comparing weather/occasion conditioning. No experimental results are claimed unless actually measured.

---

## 3. Problem Statement

Users own many clothing items but struggle to compose coherent outfits because:
- Manual categorization and tagging of every wardrobe item is tedious and error-prone.
- Visual compatibility (color, style, category balance) is hard to judge at scale.
- Context (weather, occasion, season) is ignored by most wardrobe apps.
- Most fashion recommenders push new purchases rather than helping users style what they own.

**Result:** Low wardrobe utilization, decision fatigue, and unnecessary purchases.

---

## 4. Research Gap

Most academic fashion recommendation work (FashionNet, POG, Item-to-Set Metric Learning, History-Aware Transformer) focuses on:
- E-commerce product recommendation (recommending items to buy).
- Compatibility prediction on curated, cleaned datasets (Polyvore/ISTC) without a real end-user wardrobe loop.
- Offline evaluation only, without a deployed wardrobe management system.

**Gap:** There is limited published work combining (i) automatic categorization of user-uploaded personal photos, (ii) CLIP-based personal wardrobe embeddings, (iii) a Transformer compatibility scorer with cross-attention, and (iv) live weather + occasion context in a complete, deployable web application that recommends exclusively from a user's own wardrobe.

**Positioning:** This project implements and evaluates that combined system as an academic major project. It does **not** claim to have conclusively established the research gap without a literature review; see `docs/literature_review.md` for the related-work positioning.

---

## 5. Proposed Solution

1. **Wardrobe ingestion:** Users upload clothing photos via Streamlit; FastAPI validates, stores images, and persists metadata in SQLite.
2. **Automatic categorization:** A fine-tuned ResNet18/MobileNetV2 classifies each item into Tops/Bottoms/Shoes/Outerwear/Accessories with a confidence score; users may manually correct.
3. **Embedding:** A frozen CLIP ViT-B/32 extracts a normalized 512-dim embedding per item; stored in SQLite.
4. **Compatibility scoring:** A Transformer encoder (item embedding projection + category embeddings + multi-head self-attention + learnable cross-attention query + MLP head + sigmoid) scores outfit compatibility.
5. **Context-aware recommendation:** OpenWeatherMap provides temperature/rain/season; user selects occasion (Casual/Formal/Party). Rule-based filtering + Transformer re-ranking → top-K outfits owned by the user.
6. **Feedback:** Users rate recommendations 1–5; stored for qualitative evaluation.

---

## 6. Project Novelty

- End-to-end personal wardrobe loop (upload → categorize → embed → recommend → rate), not just a compatibility model.
- CLIP embeddings + Transformer cross-attention compatibility scoring applied to user-owned items only.
- Live weather + occasion conditioning integrated into ranking.
- Complete local-first Windows deployment with Streamlit + FastAPI + SQLite.
- Genuine evaluation (FitB, CP AUC, qualitative ratings, ablation) with no fabricated metrics.

---

## 7. Functional Requirements

| ID | Requirement |
|----|-------------|
| FR-01 | User can upload a photograph of a clothing item they own. |
| FR-02 | System automatically categorizes the item (Tops/Bottoms/Shoes/Outerwear/Accessories) with confidence. |
| FR-03 | User can manually correct an auto-assigned category. |
| FR-04 | System generates and stores a CLIP embedding for each wardrobe item. |
| FR-05 | User can view, edit, and delete wardrobe items (gallery with category filters). |
| FR-06 | System generates outfit combinations exclusively from the user's owned items. |
| FR-07 | System filters outfits by live weather (temperature, rain, season) via OpenWeatherMap. |
| FR-08 | User selects an occasion (Casual/Formal/Party); outfits are filtered/re-ranked accordingly. |
| FR-09 | System scores each candidate outfit with the trained Transformer compatibility model. |
| FR-10 | System returns top-K recommendations with compatibility scores and explanations. |
| FR-11 | User rates each recommendation 1–5; ratings are stored. |
| FR-12 | Duplicate outfits and invalid category combinations are prevented. |
| FR-13 | Bounded candidate generation keeps computation tractable for large wardrobes. |
| FR-14 | If weather API is unavailable, a clearly labeled manual weather input/fallback is used (no fabricated live data). |

---

## 8. Non-Functional Requirements

| ID | Requirement |
|----|-------------|
| NF-01 | Frontend is lightweight Streamlit; no DL models loaded in frontend. |
| NF-02 | Backend is FastAPI + Uvicorn communicating via REST APIs. |
| NF-03 | Models loaded once at backend startup, not per request. |
| NF-04 | CPU and GPU (CUDA) support; graceful CPU fallback. |
| NF-05 | SQLite persists wardrobe, embeddings, ratings, and metadata locally. |
| NF-06 | Input validation: image type/size limits, path-traversal prevention. |
| NF-07 | Responsive interface working on desktop and mobile browsers. |
| NF-08 | Local Windows execution via setup/startup scripts. |
| NF-09 | No secrets committed; `.env.example` with placeholders only. |
| NF-10 | Automated tests pass; evaluation results documented or blockers identified. |

---

## 9. Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| OS | Windows 10/11 | Windows 11 |
| CPU | 4 cores | 8+ cores |
| RAM | 8 GB | 16 GB |
| Storage | 20 GB free | 50 GB SSD |
| GPU | Integrated (CPU fallback) | NVIDIA CUDA-capable (for training/inference speed) |
| Internet | Required for OpenWeatherMap + model downloads | Broadband |

**Local vs. Colab:** Inference (categorizer, CLIP, Transformer) runs locally on CPU/GPU. Model training (Polyvore) is heavy and is targeted for Google Colab when local GPU is unavailable; trained checkpoints are downloaded and loaded into FastAPI for inference.

---

## 10. Software Requirements

| Layer | Technology |
|-------|------------|
| Frontend | Python, Streamlit, Requests, Pillow |
| Backend | Python, FastAPI, Uvicorn, Pydantic, SQLite |
| AI/DL | PyTorch, Torchvision, ResNet18/MobileNetV2, CLIP ViT-B/32, Transformer Encoder, Learnable Cross-Attention, MLP head, Scikit-learn, NumPy, Pandas |
| External | OpenWeatherMap API |
| Training (offline) | Google Colab notebooks |
| Version control | Git, GitHub |
| Packaging | `requirements.txt`, `.venv`, PowerShell scripts |

---

## 11. Technology Stack

- **Language:** Python 3.11+
- **Frontend:** Streamlit
- **Backend:** FastAPI, Uvicorn
- **Data validation:** Pydantic
- **Database:** SQLite (via `sqlite3` / SQLAlchemy optional)
- **Deep learning:** PyTorch, Torchvision, `transformers`/`clip` (CLIP ViT-B/32)
- **ML utilities:** Scikit-learn, NumPy, Pandas
- **Image processing:** Pillow
- **HTTP client:** Requests
- **Weather:** OpenWeatherMap API
- **Training:** Google Colab (offline training when local GPU insufficient)
- **Version control:** Git + GitHub

---

## 12. Complete System Architecture

```mermaid
flowchart TD
    Browser[Browser / Mobile Browser]
    FE[Streamlit Frontend<br/>web_app/app.py + pages/]
    API[FastAPI Backend<br/>backend/main.py]
    VAL[Image Validation & Preprocessing<br/>backend/utils/validation.py, preprocessing.py]
    CAT[CNN Categorizer<br/>ResNet18/MobileNetV2<br/>backend/models/categorizer.py]
    EMB[CLIP Embedder<br/>ViT-B/32<br/>backend/models/embedder.py]
    DB[(SQLite Database<br/>wardrobe_items, embeddings, ratings, outfits)]
    COMPAT[Transformer Compatibility Model<br/>backend/models/compatibility.py]
    WEATHER[OpenWeatherMap API<br/>backend/utils/weather.py]
    OCC[Occasion Filter<br/>backend/utils/occasion_filter.py]
    REC[Recommendation Engine<br/>backend/services/recommendation_service.py]
    WARD[Wardrobe Service<br/>backend/services/wardrobe_service.py]

    Browser <==> FE
    FE <==> API
    API --> VAL
    API --> CAT
    API --> EMB
    API --> DB
    API --> COMPAT
    API --> WEATHER
    API --> OCC
    API --> REC
    API --> WARD
    REC --> DB
    REC --> COMPAT
    REC --> WEATHER
    REC --> OCC
```

**Data flow:**
1. User uploads item photo → Streamlit → FastAPI `POST /upload_item`.
2. Backend validates image, preprocesses, runs CNN categorizer, extracts CLIP embedding, stores item + embedding in SQLite.
3. User requests recommendations (occasion + city/manual weather) → FastAPI `GET /recommendations`.
4. Backend fetches wardrobe from SQLite, gets weather, generates bounded outfit candidates, filters by occasion/weather, scores each with Transformer, returns top-K.
5. Streamlit renders outfit cards with images, scores, explanations; user submits 1–5 rating → `POST /feedback`.

---

## 13. Module Descriptions

### Backend (`backend/`)
- `main.py` — FastAPI app, route registration, startup model loading (categorizer, CLIP embedder, Transformer compatibility), health endpoint.
- `config.py` — Pydantic settings (ports, paths, OpenWeatherMap key placeholder, device selection).
- `schemas.py` — Pydantic request/response models.
- `routes/wardrobe.py` — wardrobe CRUD endpoints.
- `routes/recommendations.py` — recommendation generation endpoint.
- `routes/feedback.py` — feedback rating endpoint.
- `models/categorizer.py` — ResNet18/MobileNetV2 wrapper (load checkpoint, predict category + confidence).
- `models/embedder.py` — CLIP ViT-B/32 wrapper (load once, extract + normalize embedding).
- `models/compatibility.py` — Transformer compatibility model (load checkpoint, score outfit).
- `database/db.py` — SQLite connection, schema init, CRUD queries.
- `services/wardrobe_service.py` — wardrobe business logic.
- `services/recommendation_service.py` — candidate generation, filtering, scoring, top-K ranking.
- `utils/weather.py` — OpenWeatherMap client + manual fallback.
- `utils/preprocessing.py` — image validation, resize, normalization.
- `utils/occasion_filter.py` — occasion-based filtering rules.
- `utils/validation.py` — image type/size validation, path-traversal prevention.
- `data/wardrobe_images/` — stored uploaded images (runtime, gitignored).
- `checkpoints/` — trained model weights (runtime, gitignored).
- `requirements.txt` — backend Python dependencies.

### Frontend (`web_app/`)
- `app.py` — Streamlit entry, page navigation, shared API client.
- `api_client.py` — HTTP client wrapping FastAPI endpoints.
- `pages/1_Upload.py` — clothing upload with category display.
- `pages/2_Wardrobe.py` — wardrobe gallery, filters, edit, delete.
- `pages/3_Recommend.py` — occasion/weather selector, generate recommendations, outfit cards, feedback.
- `pages/4_Feedback.py` — feedback history / rating submission.
- `requirements.txt` — frontend Python dependencies.

### Training (`training/`)
- `notebooks/` — Google Colab notebooks for offline training.
- `dataset.py` — Polyvore dataset loader.
- `preprocess.py` — image cleaning, splits, positive/negative sample generation.
- `train_categorizer.py` — CNN fine-tuning pipeline.
- `extract_embeddings.py` — CLIP embedding extraction for dataset.
- `train_compatibility.py` — Transformer compatibility training.

### Evaluation (`evaluation/`)
- `evaluate_fitb.py` — Fill-In-The-Blank accuracy.
- `evaluate_cp_auc.py` — Compatibility Prediction AUC.
- `ablation_study.py` — weather/occasion conditioning ablation.
- `results/` — evaluation outputs (gitignored).

### Tests (`tests/`)
- `test_api.py` — backend API tests.
- `test_database.py` — database tests.
- `test_models.py` — model unit tests.
- `test_recommendations.py` — recommendation engine tests.

### Scripts (`scripts/`)
- `setup.ps1` — venv creation, dependency install.
- `start.ps1` — launch backend + frontend.
- `stop.ps1` — stop services.

### Docs (`docs/`)
- `architecture.md`, `api_documentation.md`, `literature_review.md`, `training_guide.md`, `deployment_guide.md`, `user_manual.md`.

---

## 14. Data Flow Diagrams

### Wardrobe Upload Flow
```mermaid
sequenceDiagram
    participant U as User
    participant F as Streamlit Frontend
    participant B as FastAPI Backend
    participant V as Validation
    participant C as CNN Categorizer
    participant E as CLIP Embedder
    participant D as SQLite DB

    U->>F: Upload clothing photo
    F->>B: POST /upload_item (multipart)
    B->>V: Validate image (type, size, path traversal)
    V-->>B: OK / error
    B->>C: Predict category + confidence
    C-->>B: category, confidence
    B->>E: Extract + normalize CLIP embedding
    E-->>B: embedding (512-dim)
    B->>D: Store item, category, embedding, metadata
    D-->>B: item_id
    B-->>F: 201 + item metadata
    F-->>U: Item added to wardrobe
```

### Recommendation Flow
```mermaid
sequenceDiagram
    participant U as User
    participant F as Streamlit Frontend
    participant B as FastAPI Backend
    participant D as SQLite DB
    participant W as OpenWeatherMap
    participant C as Compatibility Model
    participant R as Recommendation Service

    U->>F: Select occasion + city (or manual weather)
    F->>B: GET /recommendations?occasion=&city=
    B->>D: Fetch user's wardrobe items + embeddings
    D-->>B: wardrobe items
    B->>W: Fetch weather (temperature, rain, season)
    W-->>B: weather summary (or fallback)
    B->>R: Generate bounded outfit candidates
    R->>R: Filter by category validity, occasion, weather
    R->>C: Score each candidate outfit
    C-->>R: compatibility scores
    R->>R: Rank top-K, deduplicate
    R-->>B: top-K outfits + scores + explanations
    B-->>F: recommendations JSON
    F-->>U: Outfit cards with images, scores, explanations
    U->>F: Rate 1-5
    F->>B: POST /feedback
    B->>D: Store rating
```

---

## 15. UML Diagrams

### Class Diagram (core domain)
```mermaid
classDiagram
    class WardrobeItem {
        +int id
        +str image_path
        +str category
        +str color_metadata
        +str formality_tag
        +str season_tag
        +list[float] embedding
        +datetime created_at
    }
    class Outfit {
        +int id
        +list[int] item_ids
        +float compatibility_score
        +str occasion
        +str weather_context
    }
    class Feedback {
        +int id
        +int outfit_id
        +int rating 1-5
        +datetime created_at
    }
    class Categorizer {
        +predict(image) -> (category, confidence)
    }
    class Embedder {
        +embed(image) -> list[float]
    }
    class CompatibilityModel {
        +score(outfit_items) -> float
    }
    class RecommendationService {
        +generate(occasion, weather, wardrobe) -> list[Outfit]
    }
    WardrobeItem "1" -- "*" Outfit : appears in
    Outfit "1" -- "*" Feedback : receives
```

### Database ER Diagram
```mermaid
erDiagram
    wardrobe_items ||--o{ outfit_items : contains
    outfit_items }o--|| wardrobe_items : references
    wardrobe_items ||--o{ feedback : receives
    feedback }o--|| wardrobe_items : for_item

    wardrobe_items {
        int id PK
        text image_path
        text category
        text color_metadata
        text formality_tag
        text season_tag
        blob embedding
        datetime created_at
    }
    outfits {
        int id PK
        text occasion
        text weather_context
        float compatibility_score
        datetime created_at
    }
    outfit_items {
        int id PK
        int outfit_id FK
        int item_id FK
        int position
    }
    feedback {
        int id PK
        int outfit_id FK
        int rating
        datetime created_at
    }
```

---

## 16. Database Schema (SQLite)

```sql
CREATE TABLE IF NOT EXISTS wardrobe_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path TEXT NOT NULL,
    category TEXT NOT NULL,          -- Tops/Bottoms/Shoes/Outerwear/Accessories
    confidence REAL,
    color_metadata TEXT,             -- JSON dominant colors
    formality_tag TEXT,              -- casual/formal/party (derived)
    season_tag TEXT,                 -- spring/summer/autumn/winter
    embedding BLOB,                  -- serialized float32 numpy array (512,)
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS outfits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    occasion TEXT,
    weather_context TEXT,
    compatibility_score REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS outfit_items (
    id INTEGER PRIMARY KEY AUTOINSERT,
    outfit_id INTEGER REFERENCES outfits(id),
    item_id INTEGER REFERENCES wardrobe_items(id),
    position INTEGER
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    outfit_id INTEGER REFERENCES outfits(id),
    rating INTEGER CHECK(rating BETWEEN 1 AND 5),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_wardrobe_category ON wardrobe_items(category);
CREATE INDEX IF NOT EXISTS idx_feedback_outfit ON feedback(outfit_id);
CREATE INDEX IF NOT EXISTS idx_outfit_items_outfit ON outfit_items(outfit_id);
```

---

## 17. API Specifications

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Backend health check |
| POST | `/upload_item` | Upload clothing image; returns item with category + embedding |
| GET | `/wardrobe` | List all wardrobe items (with optional category filter) |
| GET | `/wardrobe/{item_id}` | Get a single wardrobe item |
| PUT | `/wardrobe/{item_id}` | Update item (category correction, tags) |
| DELETE | `/wardrobe/{item_id}` | Delete a wardrobe item |
| GET | `/recommendations` | Generate top-K outfit recommendations (occasion, city/manual weather) |
| POST | `/feedback` | Submit 1–5 rating for an outfit |

Full details: `docs/api_documentation.md`.

---

## 18. Frontend Page Specifications

| Page | File | Purpose |
|------|------|---------|
| Home | `app.py` | Dashboard: wardrobe summary, quick actions |
| Upload | `pages/1_Upload.py` | Upload photo, view auto category + confidence, manual correction |
| Wardrobe | `pages/2_Wardrobe.py` | Gallery, category filters, edit, delete with confirmation |
| Recommend | `pages/3_Recommend.py` | Occasion selector, city/manual weather, generate, outfit cards, scores, explanations, feedback 1–5 |
| Feedback | `pages/4_Feedback.py` | Feedback history |

---

## 19. Deep Learning Architecture

### 19.1 CNN Categorization Methodology
- Base: ResNet18 or MobileNetV2 (ImageNet pretrained).
- Transfer learning: replace final FC with 5-class head (Tops, Bottoms, Shoes, Outerwear, Accessories).
- Fine-tune on labeled fashion data (not ImageNet directly).
- Preprocessing: resize 224×224, ImageNet normalization.
- Output: category + softmax confidence.
- Manual category correction supported in frontend.

### 19.2 CLIP Embedding Methodology
- Model: CLIP ViT-B/32 (frozen, no fine-tuning).
- Input: image preprocessed per CLIP (224×224, CLIP normalization).
- Output: 512-dim image embedding, L2-normalized.
- Stored as BLOB in SQLite; retrieved for compatibility scoring.
- Loaded once at backend startup; CPU/GPU support.

### 19.3 Transformer Architecture (Compatibility Model)
Inspired by the bottom-level outfit encoder of the History-Aware Transformer:

1. **Item embedding projection:** CLIP embeddings projected via linear layer to model dimension `d_model`.
2. **Category embeddings:** learnable embeddings per category added to item projections.
3. **Transformer encoder:** N layers of multi-head self-attention + feed-forward, with padding mask for variable-length outfits.
4. **Learnable cross-attention query:** a learnable query vector attends over encoded item features (cross-attention) to produce outfit-level representation.
5. **Outfit-level aggregation:** cross-attention output pooled → outfit feature vector.
6. **MLP classification head:** Linear → ReLU → Dropout → Linear → Sigmoid → compatibility score in [0,1].
7. **Loss:** Binary Cross-Entropy (or focal loss) on positive/negative outfit samples.
8. **Inference:** scores candidate outfits; higher = more compatible.

### 19.4 Cross-Attention Mechanism
- Query: learnable outfit-level query vector (shared across outfits).
- Keys/Values: encoded item features from Transformer encoder.
- Multi-head cross-attention aggregates item-level info into a single outfit representation conditioned on the learnable query.
- Enables scoring variable-length outfits and emphasis on compatible item subsets.

---

## 20. Dataset Requirements

- **Polyvore Outfits dataset** for compatibility model training and evaluation (non-disjoint train/val/test splits).
- Usage permissions verified; download instructions provided (no fabrication of dataset claims).
- Demo wardrobe: 30–50 clothing images (authorized or user-provided).
- Categories mapped to: Tops, Bottoms, Shoes, Outerwear, Accessories.

---

## 21. Dataset Preprocessing

- Clean and validate images (corrupt images removed).
- Train/validation/test splits preventing data leakage (no item appears in multiple splits).
- Generate positive samples (curated outfits from dataset).
- Generate negative samples (replace/mix items in positive outfits).
- Save preprocessed splits and metadata for training.

---

## 22. Model Training Strategy

- **Categorizer:** fine-tune ResNet18/MobileNetV2 on labeled fashion data; early stopping; checkpoint best val accuracy.
- **CLIP embedder:** frozen; extract embeddings for all dataset items (offline).
- **Compatibility Transformer:** train on positive/negative outfit samples; BCE/focal loss; validation AUC; early stopping; best checkpoint saved.
- Reproducible random seeds; Google Colab notebooks for offline training when local GPU insufficient.
- Trained weights loaded into FastAPI at startup; never trained during API requests.

---

## 23. Negative Sample Generation

For each positive outfit:
- **Item replacement:** replace one item with a random item from the same category (incompatible).
- **Cross-outfit mixing:** combine items from different outfits.
- Maintain category balance (e.g., one top, one bottom) to keep negatives realistic.
- Label: positive = 1, negative = 0.

---

## 24. Weather Integration

- OpenWeatherMap API: current temperature, rain condition, weather description.
- Mapped to season (spring/summer/autumn/winter) and suitability (e.g., rain → avoid certain footwear/sleeveless).
- Manual weather input fallback when API unavailable (clearly labeled, no fabricated live data).
- Config: `OPENWEATHERMAP_API_KEY` placeholder in `.env.example` (never committed).

---

## 25. Occasion Filtering

Supported occasions: Casual, Formal, Party.
- Formality tags on items guide filtering/re-ranking.
- Formal occasion: prioritize formal-tagged tops/bottoms/shoes; avoid overly casual items.
- Party occasion: allow bold/party-tagged items.
- Casual occasion: broad set with casual bias.

---

## 26. Outfit Candidate Generation

- Generate combinations from user's wardrobe (e.g., top + bottom [+ shoes + outerwear]).
- Bounded generation: cap combinations per category to avoid combinatorial explosion for large wardrobes.
- Prevent duplicate outfits (same item set).
- Prevent invalid combinations (e.g., two tops without a bottom) via category rules.
- All candidates composed exclusively of owned items.

---

## 27. Recommendation Ranking

1. Generate bounded candidate outfits.
2. Filter by weather (season/suitability).
3. Filter/re-rank by occasion (formality tags).
4. Score each with Transformer compatibility model.
5. Sort by compatibility score descending.
6. Return top-K with scores and context-based explanations.

---

## 28. Evaluation Methodology

### FITB — Fill-In-The-Blank Accuracy
- Remove one item from a known outfit; provide 4 candidates (1 correct + 3 negatives).
- Score each candidate outfit with the Transformer.
- Metric: % of times correct item receives highest score.

### CP — Compatibility Prediction AUC
- Evaluate compatible and incompatible outfits.
- Compute compatibility scores; ROC-AUC via scikit-learn.

### Qualitative Evaluation
- Upload real demo wardrobe (30–50 items).
- Generate 5–10 recommendations.
- Collect voluntary user ratings 1–5; average reported.

### Ablation Study
- With vs. without weather + occasion conditioning.
- Produce evaluation tables/graphs; report in `evaluation/results/`.

**Integrity:** No accuracy, AUC, loss, or rating is fabricated. If evaluation cannot be completed (missing data/checkpoints/compute), mark pending and provide exact execution instructions.

---

## 29. Testing Strategy

- Unit tests for database CRUD, image validation, categorizer, embedder, compatibility scoring.
- Integration tests for FastAPI endpoints (TestClient).
- Recommendation engine tests (bounded generation, filtering, ranking).
- Synthetic fixtures for automated tests (no real wardrobe photos).
- `pytest` suite run before each phase commit.

---

## 30. Security and Privacy Requirements

- Never commit: passwords, GitHub tokens, weather API keys, `.env`, wardrobe photos, private DBs, venvs, large checkpoints.
- `.gitignore` configured appropriately; `.env.example` with placeholders only.
- Validate uploaded image types/sizes; prevent path traversal.
- Wardrobe images and personal info kept local by default.
- Synthetic fixtures for tests.

---

## 31. Error Handling

- Invalid uploads → clear 400 errors (type/size limits).
- Missing model checkpoint → startup error with actionable message.
- Weather API failure → labeled manual fallback, never fabricated data.
- Empty wardrobe → empty state with guidance to upload items.
- Backend errors → JSON error responses; frontend shows user-friendly messages.

---

## 32. Deployment Strategy (Local Windows)

- `scripts/setup.ps1` — create venv, install dependencies.
- `scripts/start.ps1` — launch FastAPI (Uvicorn) + Streamlit.
- `scripts/stop.ps1` — stop services.
- Health checks: `GET /health`.
- Ports: backend 8000, frontend 8501 (configurable).
- Optional phone access over same Wi-Fi (documented; no firewall changes without permission).
- No mandatory paid services; optional cloud deployment not required.

---

## 33. GitHub Workflow

- Repository: `https://github.com/Balu-GitA/Major-Project`
- Local identity: `iamdineshreddy` / `madduladineshreddy78@gmail.com` (local config only).
- Branch: `main` (default); development on `develop` or `feature/wardrobe-system` branches.
- No force push, no history rewrite, no remote branch deletion, no merge to main without approval.
- No hardcoded tokens/keys.
- Commit message convention: `type: description` (e.g., `feat: implement FastAPI wardrobe backend`).
- If push/auth fails: stop, record blocker in `DECISIONS.md`, preserve local commits.

---

## 34. Complete Folder Structure

```
Major-Project/
├── PROJECT_PLAN.md          (immutable)
├── PROGRESS.md
├── TASKS.md
├── CHANGELOG.md
├── DECISIONS.md
├── TEST_REPORT.md
├── README.md
├── .gitignore
├── .env.example
│
├── backend/
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   ├── routes/
│   │   ├── wardrobe.py
│   │   ├── recommendations.py
│   │   └── feedback.py
│   ├── models/
│   │   ├── categorizer.py
│   │   ├── embedder.py
│   │   └── compatibility.py
│   ├── database/
│   │   └── db.py
│   ├── services/
│   │   ├── wardrobe_service.py
│   │   └── recommendation_service.py
│   ├── utils/
│   │   ├── weather.py
│   │   ├── preprocessing.py
│   │   ├── occasion_filter.py
│   │   └── validation.py
│   ├── data/
│   │   └── wardrobe_images/
│   ├── checkpoints/
│   └── requirements.txt
│
├── web_app/
│   ├── app.py
│   ├── api_client.py
│   ├── pages/
│   │   ├── 1_Upload.py
│   │   ├── 2_Wardrobe.py
│   │   ├── 3_Recommend.py
│   │   └── 4_Feedback.py
│   └── requirements.txt
│
├── training/
│   ├── notebooks/
│   ├── dataset.py
│   ├── preprocess.py
│   ├── train_categorizer.py
│   ├── extract_embeddings.py
│   └── train_compatibility.py
│
├── evaluation/
│   ├── evaluate_fitb.py
│   ├── evaluate_cp_auc.py
│   ├── ablation_study.py
│   └── results/
│
├── tests/
│   ├── test_api.py
│   ├── test_database.py
│   ├── test_models.py
│   └── test_recommendations.py
│
├── scripts/
│   ├── setup.ps1
│   ├── start.ps1
│   └── stop.ps1
│
└── docs/
    ├── architecture.md
    ├── api_documentation.md
    ├── literature_review.md
    ├── training_guide.md
    ├── deployment_guide.md
    └── user_manual.md
```

---

## 35. Phase-wise Implementation Roadmap

| Phase | Focus | Acceptance Criteria |
|-------|-------|---------------------|
| 0 | Project setup | Plan frozen; structure created; venv; deps; git; scripts; env verified |
| 1 | Dataset prep | Polyvore download instructions; splits; positive/negative samples; demo wardrobe 30–50 images |
| 2 | Backend foundation | FastAPI + SQLite; wardrobe CRUD APIs; image validation; tested independently |
| 3 | Frontend foundation | Streamlit upload/wardrobe/recommend pages; HTTP to backend; upload→display workflow |
| 4 | CNN categorization | ResNet18/MobileNetV2 fine-tuned; 5 categories; confidence; manual correction |
| 5 | CLIP embeddings | ViT-B/32 frozen; normalized 512-dim; stored in SQLite; loaded once at startup |
| 6 | Transformer compatibility | Custom architecture trained; checkpoint loaded for inference; not trained per request |
| 7 | Recommendation engine | Weather + occasion; bounded candidates; top-K from owned items only |
| 8 | Recommendation interface | Polished Streamlit page; occasion/weather; outfit cards; scores; feedback 1–5 |
| 9 | Local deployment | Windows scripts; health check; localhost tested; phone-over-Wi-Fi documented |
| 10 | Evaluation & testing | FitB, CP AUC, qualitative ratings, ablation; real results or pending blockers |
| 11 | Final documentation | README, API docs, user manual, training guide, deployment guide, viva script |

---

## 36. Acceptance Criteria per Phase

Phase complete only when:
- All planned functionality implemented and tested.
- Tracking files (`PROGRESS.md`, `TASKS.md`, `CHANGELOG.md`, `TEST_REPORT.md`) updated.
- Relevant tests pass.
- Changes committed to git.
- Phase reviewed against acceptance criteria above.

---

## 37. Potential Risks and Mitigations

| Risk | Mitigation |
|------|------------|
| No local GPU for training | Use Google Colab notebooks; download checkpoints; CPU fallback for inference |
| OpenWeatherMap key unavailable | Manual weather fallback clearly labeled; no fabricated data |
| Polyvore dataset inaccessible | Document download instructions; mark evaluation pending with exact instructions |
| Large wardrobe → combinatorial explosion | Bounded candidate generation; per-category caps |
| CLIP/Transformer cold start latency | Load models once at startup; cache |
| Untrained model presented as trained | Only load verified checkpoints; mark untrained as pending |

---

## 38. Final Project Deliverables

1. Functional web application (Streamlit + FastAPI + SQLite).
2. Trained CNN categorizer + CLIP embeddings + Transformer compatibility checkpoints.
3. Complete source under `D:\balu\Major-Project`.
4. `PROJECT_PLAN.md` (immutable) + tracking files.
5. Documentation in `docs/`.
6. Evaluation results (`evaluation/results/`) or documented pending blockers.
7. `TEST_REPORT.md` with actual results.
8. Code committed and pushed to `Balu-GitA/Major-Project`.
9. Final Delivery Report (completion status, phases, features, files, models, results, limitations, branch, commit hash, push status, local URL, run commands, demo instructions).

---

**END OF PROJECT_PLAN.md — IMMUTABLE**
