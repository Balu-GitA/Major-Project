# backend/services/recommendation_service.py
"""Recommendation engine (Phase 7).

Generates outfit candidates exclusively from the user's owned wardrobe,
applies weather/occasion filtering, scores with the Transformer compatibility
model (when a trained checkpoint is loaded), and returns top-K.

Bounded candidate generation prevents combinatorial explosion.
Never recommends items the user does not own. Never fabricates weather.
"""

from __future__ import annotations

import hashlib
from itertools import product
from typing import Dict, List, Optional

from backend.config import settings
from backend.database import db
from backend.models.compatibility import compatibility_model
from backend.utils.occasion_filter import filter_by_occasion, is_supported_occasion
from backend.utils.preprocessing import public_image_url
from backend.utils.weather import WeatherContext, weather_service


# Weather suitability by item season_tag and weather condition.
_SEASON_OK = {
    "summer": {"summer", "spring", "all-season", "", None},
    "spring": {"spring", "summer", "all-season", "", None},
    "autumn": {"autumn", "winter", "spring", "all-season", "", None},
    "winter": {"winter", "autumn", "all-season", "", None},
    "all-season": {"summer", "spring", "autumn", "winter", "all-season", "", None},
}


def _item_weather_ok(item: dict, weather: WeatherContext) -> bool:
    season_tag = (item.get("season_tag") or "all-season").lower()
    allowed = _SEASON_OK.get(weather.season, _SEASON_OK["all-season"])
    if season_tag not in allowed:
        return False
    # Simple rain rule: discourage sandals/shoes tagged summer-only? keep permissive
    return True


def _candidate_key(item_ids: List[int]) -> str:
    raw = ",".join(str(i) for i in sorted(item_ids))
    return hashlib.sha1(raw.encode()).hexdigest()


def _bounded_pick(items: List[dict], limit: int) -> List[dict]:
    # Deterministic: prefer newest items first (already ordered desc by DB), cap.
    return items[:limit]


class RecommendationService:
    def generate(
        self,
        occasion: str,
        city: Optional[str] = None,
        temperature: Optional[float] = None,
        weather_condition: Optional[str] = None,
        top_k: int = 5,
    ) -> Dict:
        if not is_supported_occasion(occasion):
            raise ValueError(f"Unsupported occasion '{occasion}'")

        wardrobe = db.get_items()
        if not wardrobe:
            return {"recommendations": [], "weather_context": "No wardrobe items available."}

        weather = weather_service.get_weather(city=city, manual_temperature=temperature, manual_condition=weather_condition)

        # Group by category
        by_cat: Dict[str, List[dict]] = {}
        for item in wardrobe:
            cat = item.get("category")
            if cat not in {"Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"}:
                continue
            if not _item_weather_ok(item, weather):
                continue
            by_cat.setdefault(cat, []).append(item)

        tops = _bounded_pick(by_cat.get("Tops", []), 8)
        bottoms = _bounded_pick(by_cat.get("Bottoms", []), 8)
        shoes = _bounded_pick(by_cat.get("Shoes", []), 6)
        outer = _bounded_pick(by_cat.get("Outerwear", []), 4)
        accessories = _bounded_pick(by_cat.get("Accessories", []), 4)

        if not tops or not bottoms:
            return {
                "recommendations": [],
                "weather_context": weather.summary,
                "message": "Need at least one Top and one Bottom in your wardrobe to generate outfits.",
            }

        # Bounded candidate generation: core outfits are top+bottom(+shoes), optional outer/accessory.
        candidates: List[Dict] = []
        seen = set()

        def add_candidate(items: List[dict]):
            ids = [it["id"] for it in items]
            key = _candidate_key(ids)
            if key in seen:
                return
            seen.add(key)
            candidates.append({"items": items, "item_ids": ids})

        # Core combos
        for t, b in product(tops[:6], bottoms[:6]):
            base = [t, b]
            if shoes:
                for s in shoes[:3]:
                    add_candidate(base + [s])
            else:
                add_candidate(base)
            # Add outerwear in colder weather
            if outer and weather.season in {"autumn", "winter", "all-season"}:
                add_candidate(base + [outer[0]])
            if accessories:
                add_candidate(base + [accessories[0]])
            if len(candidates) >= 60:
                break
            if len(candidates) >= 60:
                break

        candidates = candidates[:60]
        candidates = filter_by_occasion(candidates, occasion)

        # Ensure the checkpoint load is attempted once so status reporting is
        # accurate even when no candidate can be scored.
        compatibility_model.load()
        model_loaded = compatibility_model.is_loaded()

        rerank_w = max(0.0, min(1.0, float(getattr(settings, "occasion_rerank_weight", 0.35))))
        model_w = 1.0 - rerank_w

        # Score candidates
        scored: List[Dict] = []
        for c in candidates:
            items = c["items"]
            embeddings = [it.get("embedding") for it in items]
            cats = [it.get("category", "Other") for it in items]
            score = None
            if all(e is not None for e in embeddings):
                try:
                    import numpy as np

                    emb_arrays = [np.asarray(e, dtype=np.float32) for e in embeddings]
                    score = compatibility_model.score_outfit(emb_arrays, cats)
                except Exception:  # noqa: BLE001
                    score = None
            # Fallback heuristic when model/checkpoint/embeddings unavailable
            if score is None:
                score = 0.45 + 0.4 * c.get("occasion_score", 0.5)
                score = max(0.0, min(0.99, score))
                c["score_source"] = "heuristic"
            else:
                # Blend with occasion/weather for explainability
                score = model_w * float(score) + rerank_w * float(c.get("occasion_score", 0.5))
                c["score_source"] = "transformer+context"

            explanation = (
                f"Occasion: {occasion} ({c.get('occasion_reason','')}); "
                f"Weather: {weather.summary}; "
                f"Scoring: {c.get('score_source')}"
            )
            scored.append(
                {
                    "item_ids": c["item_ids"],
                    "items": [
                        {
                            "item_id": it["id"],
                            "image_path": it.get("image_path", ""),
                            "image_url": public_image_url(it.get("image_path")),
                            "category": it.get("category", ""),
                        }
                        for it in items
                    ],
                    "compatibility_score": round(float(score), 4),
                    "explanation": explanation,
                }
            )

        scored.sort(key=lambda x: x["compatibility_score"], reverse=True)
        top = scored[:top_k]

        # Persist outfits for feedback
        results = []
        for rec in top:
            outfit_id = db.add_outfit(occasion, weather.summary, rec["compatibility_score"], rec["item_ids"])
            rec["outfit_id"] = outfit_id
            rec.pop("item_ids", None)
            results.append(rec)

        return {
            "recommendations": results,
            "weather_context": weather.summary,
            "model_loaded": model_loaded,
            "model_error": compatibility_model.load_error,
        }


recommendation_service = RecommendationService()
