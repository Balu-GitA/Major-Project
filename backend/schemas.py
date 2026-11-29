# backend/schemas.py
"""Pydantic request/response schemas for the FastAPI API."""

from datetime import datetime
from typing import List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


# --- Wardrobe item ---
class WardrobeItemBase(BaseModel):
    category: str = Field(..., description="Tops/Bottoms/Shoes/Outerwear/Accessories")
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    color_metadata: Optional[str] = Field(None, description="JSON dominant colors")
    formality_tag: Optional[str] = Field(None, description="casual/formal/party")
    season_tag: Optional[str] = Field(None, description="spring/summer/autumn/winter")


class WardrobeItemCreate(WardrobeItemBase):
    image_path: str


class WardrobeItemUpdate(BaseModel):
    category: Optional[str] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    color_metadata: Optional[str] = None
    formality_tag: Optional[str] = None
    season_tag: Optional[str] = None


class WardrobeItemOut(WardrobeItemBase):
    id: int
    image_path: str
    image_url: Optional[str] = None
    embedding: Optional[List[float]] = None
    created_at: datetime

    model_config = {"from_attributes": True}


# --- Recommendation ---
class RecommendationRequest(BaseModel):
    occasion: str = Field(..., description="Casual/Formal/Party")
    city: Optional[str] = Field(None, description="City name for live weather")
    temperature: Optional[float] = Field(None, description="Manual temperature override (°C)")
    weather_condition: Optional[str] = Field(None, description="Manual weather condition override")
    top_k: int = Field(5, ge=1, le=20)


class OutfitItemOut(BaseModel):
    item_id: int
    image_path: str
    image_url: Optional[str] = None
    category: str


class RecommendationOut(BaseModel):
    outfit_id: int
    items: List[OutfitItemOut]
    compatibility_score: float = Field(..., ge=0.0, le=1.0)
    explanation: str


class RecommendationList(BaseModel):
    recommendations: List[RecommendationOut]
    weather_context: Optional[str] = None
    message: Optional[str] = None
    model_loaded: Optional[bool] = None
    model_error: Optional[str] = None


# --- Feedback ---
class FeedbackCreate(BaseModel):
    outfit_id: int
    rating: int = Field(..., ge=1, le=5)


class FeedbackOut(BaseModel):
    id: int
    outfit_id: int
    rating: int
    created_at: datetime

    model_config = {"from_attributes": True}


# --- Health ---
class HealthOut(BaseModel):
    status: str
    service: str = "fashion-recommendation-backend"
