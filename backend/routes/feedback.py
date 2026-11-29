# backend/routes/feedback.py
"""Feedback endpoints (Phase 8)."""

from fastapi import APIRouter, HTTPException

from backend.database import db
from backend.schemas import FeedbackCreate, FeedbackOut

router = APIRouter()


@router.post("/feedback", response_model=FeedbackOut, summary="Submit outfit feedback")
def submit_feedback(feedback: FeedbackCreate):
    outfit_id = feedback.outfit_id
    rating = feedback.rating
    new_id = db.add_feedback(outfit_id, rating)
    return {
        "id": new_id,
        "outfit_id": outfit_id,
        "rating": rating,
        "created_at": None,
    }


@router.get(
    "/feedback/{outfit_id}",
    response_model=list[FeedbackOut],
    summary="Get feedback for an outfit",
)
def get_feedback(outfit_id: int):
    return db.get_feedback_for_outfit(outfit_id)
