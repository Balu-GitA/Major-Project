# Real Wardrobe Testing Guide (30–50 Photos)

This guide covers end-to-end manual testing using 30–50 real clothing photographs, an anonymous user feedback form, and the analysis workflow.

---

## 1. Preparing 30–50 Real Clothing Photographs

Collect **30–50 distinct garment photos** (JPEG/PNG/WEBP, ≤ 10 MB each) from your own wardrobe:

| Category | Recommended Count | Examples |
|---|---:|---|
| Tops | 10–15 | T-shirts, shirts, blouses, sweaters |
| Bottoms | 8–12 | Jeans, trousers, chinos, skirts |
| Shoes | 6–10 | Sneakers, loafers, dress shoes, boots |
| Outerwear | 3–6 | Jackets, coats, blazers, hoodies |
| Accessories | 3–7 | Watches, belts, bags, sunglasses |

**Photo tips:**
- Lay items flat on a neutral surface or hang on a plain background.
- Avoid uploading the exact same image twice (SHA-256 duplicate detection will reject duplicates with HTTP 409).
- Use the **Upload** page to verify auto-categorization, and correct any misclassified items (e.g., Outerwear predicted as Tops) using the category selector.

---

## 2. Structured Manual Testing Checklist

| # | Area | Action | Expected Result | Pass / Fail |
|---|---|---|---|---|
| 1 | Startup | Start backend (`uvicorn`) and frontend (`streamlit`) | `/health` returns `200 OK`; `models.categorizer.loaded=true`, `models.compatibility.loaded=true` | |
| 2 | Upload | Upload 30–50 clothing photos via **Upload** page | Each item receives predicted category, confidence, dominant color, and 512-dim CLIP embedding | |
| 3 | Duplicate check | Re-upload an identical photo | Backend returns HTTP `409 Conflict`; UI displays duplicate-image warning | |
| 4 | Invalid file | Upload a non-image file (e.g., `.txt` renamed `.jpg`) | Backend returns HTTP `400/422`; UI shows validation error | |
| 5 | Wardrobe CRUD | Filter by category, edit tags/category, delete one test item | Changes persist across page reload; deleted item no longer appears | |
| 6 | Recommendations (Casual + Clear) | Generate top-5 outfits for `Casual`, `22°C`, `clear` | Outfits contain only owned items; `Scoring: transformer+context` shown in explanation | |
| 7 | Recommendations (Cold/Rainy) | Generate top-5 outfits for `Casual`, `5°C`, `snow` or `12°C`, `rain` | Winter/all-season items & Outerwear prioritized; no summer-only items | |
| 8 | Recommendations (Formal/Party) | Switch occasion to `Formal` and `Party` | Explanations reflect occasion; scores update | |
| 9 | Weather API fallback | Disable internet or omit `OPENWEATHER_API_KEY` and use manual weather | App falls back cleanly without crashing; uses manual temperature/condition | |
| 10 | Feedback | Submit like/dislike or 1–5 rating on **Recommendations** / **Feedback** page | Feedback persists in SQLite `feedback` table | |
| 11 | Mobile Wi-Fi | Open `http://<PC_LOCAL_IP>:8501` on phone over same Wi-Fi | Pages load, images render, and recommendations work | |

---

## 3. Anonymous User Feedback Form

Participants rate **3–5 generated outfits** without providing personally identifiable information:

- **Session ID (anonymous code, e.g., `U01`):** `__________`
- **Outfit ID:** `__________`
- **Occasion tested:** `[ ] Casual   [ ] Formal   [ ] Party`
- **Weather tested:** `______________________`

Rate each statement from **1 (Strongly Disagree / Poor)** to **5 (Strongly Agree / Excellent)**:

1. **Outfit Compatibility:** The items in this outfit look visually coordinated together.  
   `[ ] 1   [ ] 2   [ ] 3   [ ] 4   [ ] 5`
2. **Weather Appropriateness:** This outfit is suitable for the tested temperature/weather.  
   `[ ] 1   [ ] 2   [ ] 3   [ ] 4   [ ] 5`
3. **Occasion Fit:** This outfit is appropriate for the selected occasion.  
   `[ ] 1   [ ] 2   [ ] 3   [ ] 4   [ ] 5`
4. **Overall Satisfaction:** I would consider wearing this outfit in real life.  
   `[ ] 1   [ ] 2   [ ] 3   [ ] 4   [ ] 5`
5. **Would you wear this outfit?** `[ ] Yes   [ ] No`
6. **Optional comments:** `___________________________________________________________`

---

## 4. Recording and Analyzing Feedback

1. Enter collected responses into a copy of `evaluation/templates/user_feedback_template.csv` (e.g., `evaluation/results/user_feedback_collected.csv`).
2. Run the analysis script:
   ```powershell
   .\.venv\Scripts\python.exe evaluation\analyze_user_feedback.py `
       --csv evaluation\results\user_feedback_collected.csv `
       --db backend\data\wardrobe.db `
       --output evaluation\results\qualitative.json
   ```
3. The script outputs real summary statistics (count, mean, median, stddev, per-occasion breakdown) and never fabricates ratings when no rows are present.
