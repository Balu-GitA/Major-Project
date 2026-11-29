# backend/routes/recommendations.py
"""Recommendation endpoints (Phase 7)."""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from backend.schemas import RecommendationList, RecommendationRequest

router = APIRouter()


@router.get(
    "/recommendations",
    response_model=RecommendationList,
    summary="Generate outfit recommendations",
)
def get_recommendations(
    occasion: str = Query(..., description="Casual/Formal/Party"),
    city: Optional[str] = Query(None, description="City for live weather"),
    temperature: Optional[float] = Query(None, description="Manual temperature (°C)"),
    weather_condition: Optional[str] = Query(None, description="Manual weather condition"),
    top_k: int = Query(5, ge=1, le=20),
):
    # Phase 7 implementation: weather + occasion + Transformer scoring.
    # Placeholder returns empty with clear message until Phase 7 is implemented.
    raise HTTPException(
        status_code=501,
        detail="Recommendation engine not yet implemented (Phase 7).",
    )


@router.post(
    "/recommendations",
    response_model=RecommendationList,
    summary="Generate outfit recommendations (POST body)",
)
def get_recommendations_post(req: RecommendationRequest):
    raise HTTPException(
        status_code=501,
        detail="Recommendation engine not yet implemented (Phase 7).",
    )
