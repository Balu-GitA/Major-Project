# User Manual

## Overview
Smart Digital Wardrobe recommends outfits **only from clothes you own**. You upload clothing photos, manage your wardrobe, and generate occasion/weather-aware outfit recommendations.

## 1. Start the app
Run `scripts/start.ps1` (Windows) or start backend+frontend manually. Open http://127.0.0.1:8501.

## 2. Upload an item
- Go to **Upload Item**.
- Select image (JPG/PNG/WebP/BMP, max 8 MB).
- Choose category (Tops/Bottoms/Shoes/Outerwear/Accessories), formality, season.
- Click Upload. The backend validates the image, stores it locally, computes dominant color, and attempts CLIP embedding.
- If the same image is uploaded again, the app reports duplicate (409).

## 3. Manage wardrobe
- Go to **Wardrobe**.
- Filter by category.
- Edit category (manual correction) and Save.
- Delete with confirmation. Image file and DB record are removed.

## 4. Get recommendations
- Go to **Recommendations**.
- Select occasion: Casual/Formal/Party.
- Provide city for live weather (requires `OPENWEATHERMAP_API_KEY`) or manual temperature/condition.
- Click **Generate Recommendations**.
- Review outfit cards: items, compatibility score, explanation. All items are from your wardrobe.

## 5. Submit feedback
- Use rating 1–5 on recommended outfit/feedback page.
- Feedback is stored in SQLite for evaluation/analysis.

## Important notes
- No external shopping items are recommended.
- If weather API unavailable, app uses manual/labeled fallback - no fabricated live weather.
- If compatibility checkpoint is missing, scores may be labeled `heuristic`; this is not a trained-model evaluation result.
- Keep wardrobe photos local; do not commit `.env` or personal images.