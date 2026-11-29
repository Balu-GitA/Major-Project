# Major-Project

Project Brief: Own-Wardrobe Outfit Recommender (Web Application)
Project Title
Deep Learning-Based Personalized Fashion Recommendation and Smart Digital Wardrobe System
One-Line Summary
Build a web application where a user uploads photos of clothes they own, and the system recommends outfit combinations from ONLY those items, factoring in weather and occasion — unlike existing fashion recommenders which pick from an infinite external shopping catalog. The app runs in any browser (laptop or phone) with nothing to install.
Research Gap / Novelty Statement
Prior work in personalized fashion recommendation (FashionNet, POG, HAT, item-to-set metric learning) recommends from open/external product catalogs (millions of shop items), aiming to get users to buy something new. Older personal-wardrobe systems (Tangseng et al. 2017, IEEE wardrobe systems 2020/2023) exist but use simpler techniques — CNN feature pooling or classical ML with hand-crafted features — predating attention/Transformer-based compatibility modeling. This project applies modern Transformer-based compatibility scoring (inspired by the History-Aware Transformer, HAT 2024) and CLIP embeddings to the closed, personal-wardrobe setting, combined with real-world weather + occasion conditioning, delivered as a browser-based web application.
Objectives
Build a digital wardrobe module: users upload clothing photos through the web interface, auto-categorized into top/bottom/shoes/outerwear/accessory using a CNN classifier.
Build an image embedding pipeline using a pretrained model (CLIP ViT-B/32) to convert each wardrobe item into a feature vector capturing visual style/color/pattern.
Build an outfit compatibility scoring model: a Transformer encoder with cross-attention (adapted from HAT) that scores combinations of the user's OWN wardrobe items — NOT an external catalog. Candidate pool = user's own N items only.
Add context conditioning: integrate a weather API (temperature/rain/season) and an occasion tag (casual/formal/party) to filter/re-rank recommendations before/after compatibility scoring.
Deliver the system as a web application (Python frontend + Python backend) accessible from any browser on laptop or phone, with no installation required.
Evaluate the system using FITB (Fill-In-The-Blank) accuracy and CP (Compatibility Prediction) AUC on the Polyvore Outfits dataset, plus a small qualitative user rating study on a real demo wardrobe using the web app.
Why a Frontend / Backend Split (Design Decision)
The deep learning models (CNN categorizer, CLIP, Transformer compatibility scorer) are heavy, so they are kept in a separate backend service, and the web interface stays lightweight:
Web frontend (Streamlit): Handles photo upload, displays the wardrobe grid, shows recommendations. Contains NO AI models itself. Pure Python, no HTML/CSS/JS needed.
Backend server (FastAPI): Does all the heavy lifting. Runs PyTorch, CLIP, and the Transformer compatibility model. Exposes simple REST API endpoints.
The frontend talks to the backend over HTTP using simple requests.
For development/demo/viva purposes, both run locally on a laptop (`localhost`). Optionally, anyone on the same WiFi can open the app on their phone's browser using the laptop's local IP address — no installation, no paid cloud hosting required.
System Architecture
```
                    BROWSER (laptop or phone)
                    -------------------------
                    Streamlit web frontend (Python)
                    - Upload photo page
                    - Wardrobe grid page
                    - Occasion selector + Recommend button
                    - Displays results returned by backend
                                |
                                |  HTTP REST calls (JSON)
                                v
                    BACKEND SERVER (FastAPI, runs on laptop/cloud)
                    ---------------------------------------------
\\\[POST /upload\\\_item]  -->  CNN Categorizer (ResNet18/MobileNetV2)
                     -->  CLIP ViT-B/32 embedding
                     -->  stored in SQLite (image path, category, embedding, formality tag)

\\\[GET /recommend?occasion=casual]
                     -->  Fetch weather via OpenWeatherMap API
                     -->  Rule-based filter (weather + occasion) narrows candidate items
                     -->  Transformer + Cross-Attention Compatibility Scorer
                          scores all valid outfit combinations from the
                          FILTERED candidate pool (brute-force over user's
                          own items — pool is small, no large-scale search needed)
                     -->  Returns top-K ranked outfit recommendations as JSON
```
Tech Stack (Pure Python, Web Application)
Layer	Tool	Runs where
Web frontend	Streamlit (Python)	Browser UI, served from laptop or cloud
Backend / API	FastAPI	Laptop (dev/demo) or free cloud host (Render/Railway/Hugging Face Spaces)
Deep Learning framework	PyTorch	Backend only
Item categorization model	ResNet18 or MobileNetV2 (transfer learning, fine-tuned)	Backend only
Image embedding model	CLIP ViT-B/32 (via `open\\\_clip` or Hugging Face `transformers`, frozen)	Backend only
Compatibility scoring model	Custom Transformer encoder + learnable cross-attention layer + MLP output head (sigmoid), trained from scratch on Polyvore	Backend only
Context conditioning	Plain Python rule-based logic (if/else on weather + occasion) — NOT machine learning	Backend only
Weather data	OpenWeatherMap API via `requests`	Backend only
Database	SQLite via Python's built-in `sqlite3`	Backend only
Communication	REST API (JSON over HTTP)	Between Streamlit frontend and backend
Evaluation	`scikit-learn` (`roc\\\_auc\\\_score` for CP-AUC), custom Python logic for FITB accuracy	Dev/notebook environment
Dev environment	Google Colab (free GPU) for model training; Antigravity IDE for web app + backend development	Both
Deployment (optional)	Run locally for viva; or Streamlit Community Cloud (frontend) + Render/Hugging Face Spaces (backend) for a public link	Cloud
Algorithm Summary Table
Component	Algorithm	Type	Deep Learning?
Item categorization	ResNet18 / MobileNetV2 (transfer learning)	Supervised CNN classifier	Yes
Feature extraction	CLIP (ViT-B/32)	Pretrained embedding model (Vision Transformer)	Yes
Compatibility scoring	Transformer encoder + cross-attention (adapted from HAT)	Deep learning, self-attention	Yes
Context conditioning	Rule-based filtering (weather + occasion)	Non-ML, logic-based	No
Evaluation	FITB accuracy, CP-AUC	Evaluation metrics	N/A
Datasetsn
Polyvore Outfits dataset — public benchmark dataset (also used by FashionNet, POG, HAT) — used to pretrain and formally evaluate the compatibility scoring model (FITB accuracy, CP-AUC).
Demo wardrobe dataset — 30-50 real clothing item photos (self-collected), uploaded through the actual web app to demonstrate the full working pipeline end-to-end.
Compatibility Model Training Details
Positive samples: real curated outfits from Polyvore Outfits.
Negative samples: randomly mixed items across different outfits (shuffle items across outfits to create "fake" combinations).
Loss function: binary cross-entropy or focal loss (as used in HAT) between predicted compatibility score and label (1 = real outfit, 0 = random outfit).
Architecture reference: Follow the general structure of the History-Aware Transformer (HAT) bottom-level encoder — a Transformer encoder over item embeddings, followed by a cross-attention layer with a learnable query vector that weighs each item's importance, producing a single pooled outfit embedding, then an MLP + sigmoid head for the final compatibility score.
Key simplification vs. HAT: No purchase-history / top-level personalization encoder is required, since personalization here comes from the fact that the candidate pool IS the user's own wardrobe, not from a separate user-history signal.
Training happens offline (Colab), not inside the FastAPI backend at request-time — the trained model weights are loaded once when the backend server starts.
Evaluation Plan
FITB (Fill-In-The-Blank) accuracy: Mask one item in a known outfit, present 4 candidates (1 correct + 3 random), check if the model scores the correct item highest. Report as % correct. Done offline on Polyvore test split.
CP (Compatibility Prediction) AUC: Build a balanced set of real vs. randomly-mixed outfits, score all with the model, compute ROC-AUC. Done offline on Polyvore test split.
Qualitative user study: Using the web app, upload a 30-50 item demo wardrobe, generate 5-10 outfit recommendations, have a few real users rate each 1-5 on the app itself ("would you wear this?"), report average rating.
(Optional) Ablation study: Compare recommendation quality/ratings WITH vs WITHOUT weather/occasion conditioning to demonstrate the contextual layer adds value.
Suggested Build Phases
Phase 0 — Setup: Python environment (backend + Streamlit), GitHub repo with two folders (`backend/` and `web\\\_app/`).
Phase 1 — Data collection: Download Polyvore Outfits dataset; collect/clean a 30-50 item personal demo wardrobe photo set.
Phase 2 — Backend skeleton: Build a minimal FastAPI server with `/upload\\\_item` (saves image + inserts a placeholder DB row) and `/wardrobe` (lists items) endpoints, backed by SQLite.
Phase 3 — Web frontend skeleton: Build a minimal Streamlit app with an upload page and a wardrobe grid page, calling the backend's `/upload\\\_item` and `/wardrobe` endpoints. Confirm frontend-to-backend communication works end-to-end before adding any AI.
Phase 4 — Wardrobe categorization model: Integrate ResNet18/MobileNetV2 into the `/upload\\\_item` endpoint so uploaded photos get auto-categorized; test using the web app.
Phase 5 — Image embedding: Integrate CLIP ViT-B/32 into the backend to generate and store embeddings for each uploaded item.
Phase 6 — Compatibility scoring model (core): Build and train the Transformer + cross-attention model on Polyvore (offline, Colab); load the trained model into the FastAPI backend; add a `/recommend` endpoint.
Phase 7 — Context conditioning: Integrate OpenWeatherMap API and rule-based weather/occasion filtering into the `/recommend` endpoint logic.
Phase 8 — Web recommend page: Build the occasion selector + "Get Recommendations" button in Streamlit, calling `/recommend` and displaying the returned outfit combinations with images.
Phase 9 — Deployment: Run the full app locally (`uvicorn` for backend, `streamlit run` for frontend); test on laptop browser and on a phone browser via the local network. Optionally deploy to a free cloud host for a shareable public link.
Phase 10 — Evaluation & testing: Run FITB/CP-AUC on Polyvore (offline); run qualitative rating study using the web app; optional ablation study.
Phase 11 — Documentation: Final report, literature review, architecture diagram, demo video (showing the web app running in a browser), GitHub README.
Suggested Repo Structure
```
wardrobe\\\_project/
├── backend/
│   ├── main.py                  # FastAPI app entry point, defines all routes
│   ├── models/
│   │   ├── categorizer.py       # ResNet/MobileNet classification logic
│   │   ├── embedder.py          # CLIP embedding logic
│   │   └── compatibility.py     # Transformer compatibility scoring model
│   ├── database/
│   │   └── db.py                # SQLite setup + helper functions
│   ├── utils/
│   │   └── weather.py           # OpenWeatherMap API calls
│   ├── data/
│   │   └── wardrobe\\\_images/     # uploaded photos stored here
│   └── requirements.txt
│
├── web\\\_app/
│   ├── app.py                   # Streamlit entry point
│   ├── pages/
│   │   ├── 1\\\_Upload.py
│   │   ├── 2\\\_Wardrobe.py
│   │   └── 3\\\_Recommend.py
│   ├── api\\\_client.py            # helper functions for calling the FastAPI backend
│   └── requirements.txt
│
└── README.md
```
Instructions for the Coding Agent
Build this in the following order, confirming each phase works before moving to the next:
Set up the two-folder repo structure shown above (`backend/` and `web\\\_app/`).
Build the FastAPI backend skeleton first (Phase 2): `/upload\\\_item` and `/wardrobe` endpoints backed by SQLite. Test with `curl` or FastAPI's built-in `/docs` page before touching the frontend.
Build the Streamlit web frontend skeleton (Phase 3): an upload page and a wardrobe grid page that call the backend over HTTP. Run it in the browser on the laptop first, then confirm it also opens on a phone browser over the local network.
Only after the skeleton (upload -> categorize placeholder -> store -> display) works end-to-end between frontend and backend, proceed to integrate the real AI models one at a time: categorizer (Phase 4), embedder (Phase 5), compatibility scorer (Phase 6), context conditioning (Phase 7).
Build the recommend page on the frontend last (Phase 8), once the backend's `/recommend` endpoint is fully working and testable via `/docs` or `curl`.
Handle deployment (Phase 9) only once the full pipeline works reliably end-to-end.
Reference papers for algorithm details (do not reproduce their text, only their described methods):
FashionNet (He & Hu, 2018) — two-stage CNN + fine-tuning for outfit compatibility
POG (Chen et al., Alibaba, 2019) — Transformer masked-item prediction (FOM) + encoder-decoder generation
History-Aware Transformer / HAT (Jung et al., 2024) — stacked Transformer with cross-attention outfit embeddings, contrastive + adaptive margin losses (arXiv:2407.00289)


Item-to-Set Metric Learning (Zheng et al., 2020) — multi-modal embedding + importance-weighted item-to-set distance
