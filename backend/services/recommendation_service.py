# backend/services/recommendation_service.py
"""Recommendation engine (Phase 7).

Placeholder stub. Real implementation: bounded candidate generation, weather
+ occasion filtering, Transformer compatibility scoring, top-K ranking.
"""

from typing import List, Optional


class RecommendationService:
    def generate(
        self,
        occasion: str,
        city: Optional[str] = None,
        temperature: Optional[float] = None,
        weather_condition: Optional[str] = None,
        top_k: int = 5,
    ) -> List[dict]:
        """Return top-K outfit recommendations. Not implemented until Phase 7."""
        return []


recommendation_service = RecommendationService()
