# backend/routes/recommendations.py
"""Recommendation endpoints (Phase 7)."""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from backend.schemas import RecommendationList, RecommendationRequest
from backend.services.recommendation_service import recommendation_service
from backend.utils.occasion_filter import is_supported_occasion

router = APIRouter()


def _generate(occasion: str, city: Optional[str], temperature: Optional[float], weather_condition: Optional[str], top_k: int):
    if not is_supported_occasion(occasion):
        raise HTTPException(status_code=422, detail=f"Unsupported occasion '{occasion}'. Use Casual/Formal/Party.")
    try:
        result = recommendation_service.generate(
            occasion=occasion,
            city=city,
            temperature=temperature,
            weather_condition=weather_condition,
            top_k=top_k,
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {exc}") from exc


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
    return _generate(occasion, city, temperature, weather_condition, top_k)


@router.post(
    "/recommendations",
    response_model=RecommendationList,
    summary="Generate outfit recommendations (POST body)",
)
def get_recommendations_post(req: RecommendationRequest):
    return _generate(req.occasion, req.city, req.temperature, req.weather_condition, req.top_k)

