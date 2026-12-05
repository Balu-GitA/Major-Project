# Final Demonstration & Screenshot Checklist

## 1. Pre-Demo Environment Checklist
- [ ] Confirm `backend/checkpoints/categorizer.pt` and `backend/checkpoints/compatibility.pt` exist.
- [ ] Run `.\scripts\start.ps1` (or `.\scripts\start.ps1 -Lan` for phone demo over Wi-Fi).
- [ ] Verify `http://127.0.0.1:8000/health` returns `status: "ok"` with `categorizer.loaded: true` and `compatibility.loaded: true`.
- [ ] Verify `http://127.0.0.1:8501` loads the Streamlit Home dashboard cleanly.

## 2. Live Demonstration Flow (5–7 Minutes)
1. **Home Dashboard:** Show wardrobe summary metrics and backend model status.
2. **Upload & Auto-Categorization (`1_Upload.py`):**
   - Upload a garment photo with category left on auto-detect; show predicted category, confidence, dominant color, and stored CLIP embedding.
   - Re-upload the same photo to demonstrate SHA-256 duplicate rejection (`HTTP 409`).
3. **Wardrobe Management (`2_Wardrobe.py`):**
   - Filter by category, edit an item's `formality_tag` or `season_tag`, and show persistence.
4. **Context-Aware Recommendations (`3_Recommend.py`):**
   - Generate outfits for **Casual + 22°C Clear** (show `Scoring: transformer+context` and owned-only items).
   - Switch to **Cold/Rainy (5°C Snow)** to show winter/outerwear adaptation.
   - Switch to **Formal** to show formal-item prioritization and party-item exclusion (with graceful fallback when formal items are absent).
5. **Feedback (`4_Feedback.py`):** Submit a 1–5 rating and show it persisted.
6. **Honest Evaluation Summary:** Present CNN held-out accuracy (`98.41%`), weak-supervision compatibility AUC (`0.8328`), extended context ablation, and clearly state that Polyvore FITB/CP-AUC remain blocked without official images.

## 3. Required Screenshots for Final Report / Slides
- [ ] `01_health_swagger.png` — FastAPI Swagger `/docs` and `/health` JSON response.
- [ ] `02_home_dashboard.png` — Streamlit Home page with wardrobe counts.
- [ ] `03_upload_autocategorize.png` — Upload page showing auto-predicted category & confidence.
- [ ] `04_duplicate_rejection.png` — Duplicate image upload warning (`HTTP 409`).
- [ ] `05_wardrobe_gallery.png` — Wardrobe gallery with category filter and edit/delete controls.
- [ ] `06_recommend_casual_clear.png` — Casual + Clear outfit cards with `transformer+context` explanation.
- [ ] `07_recommend_cold_rainy.png` — Cold/Snow outfit cards showing Outerwear inclusion.
- [ ] `08_recommend_formal.png` — Formal occasion recommendations.
- [ ] `09_feedback_page.png` — Feedback submission and saved ratings.
- [ ] `10_mobile_browser.png` — Mobile browser screenshot over local Wi-Fi (`http://<PC_IP>:8501`).
