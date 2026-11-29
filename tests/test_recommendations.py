# tests/test_recommendations.py
"""Recommendation engine tests (Phase 7)."""

from backend.services.recommendation_service import RecommendationService


def test_generate_placeholder():
    svc = RecommendationService()
    result = svc.generate("Casual", top_k=5)
    assert result == []
