# backend/routes/feedback.py
"""Feedback endpoints (Phase 2/8)."""

from fastapi import APIRouter, HTTPException

from backend.database import db
from backend.schemas import FeedbackCreate, FeedbackOut

router = APIRouter()


@router.post("/feedback", response_model=FeedbackOut, summary="Submit outfit feedback")
def submit_feedback(feedback: FeedbackCreate):
    new_id = db.add_feedback(feedback.outfit_id, feedback.rating)
    record = db.get_feedback_by_id(new_id)
    if not record:
        raise HTTPException(status_code=500, detail="Feedback could not be saved")
    return record


@router.get(
    "/feedback/{outfit_id}",
    response_model=list[FeedbackOut],
    summary="Get feedback for an outfit",
)
def get_feedback(outfit_id: int):
    return db.get_feedback_for_outfit(outfit_id)
