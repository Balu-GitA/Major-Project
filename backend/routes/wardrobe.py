# backend/routes/wardrobe.py
"""Wardrobe CRUD endpoints."""

import os
import shutil
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from backend.config import settings
from backend.database import db
from backend.schemas import (
    WardrobeItemCreate,
    WardrobeItemOut,
    WardrobeItemUpdate,
)

router = APIRouter()

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_FILE_SIZE_MB = 8


def _validate_image_file(file: UploadFile) -> Path:
    """Validate uploaded image: extension, size, safe filename."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="No filename provided."
        )
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image type '{suffix}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )
    # Prevent path traversal: use only the basename, then a UUID prefix.
    safe_name = f"{uuid.uuid4().hex}{suffix}"
    settings.wardrobe_image_dir.mkdir(parents=True, exist_ok=True)
    return settings.wardrobe_image_dir / safe_name


@router.post(
    "/upload_item",
    response_model=WardrobeItemOut,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a clothing item",
)
async def upload_item(
    file: UploadFile = File(...),
    category: Optional[str] = Form(None),
    confidence: Optional[float] = Form(None),
    formality_tag: Optional[str] = Form(None),
    season_tag: Optional[str] = Form(None),
    color_metadata: Optional[str] = Form(None),
):
    dest = _validate_image_file(file)
    try:
        with dest.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save image: {exc}",
        )
    finally:
        file.file.close()

    item_id = db.add_item(
        image_path=str(dest),
        category=category or "uncategorized",
        confidence=confidence,
        color_metadata=color_metadata,
        formality_tag=formality_tag,
        season_tag=season_tag,
        embedding=None,  # CLIP embedding added in Phase 5
    )
    item = db.get_item(item_id)
    if not item:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Item saved but could not be retrieved.",
        )
    return item


@router.get("/", response_model=List[WardrobeItemOut], summary="List wardrobe items")
def list_items(category: Optional[str] = None):
    return db.get_items(category=category)


@router.get("/{item_id}", response_model=WardrobeItemOut, summary="Get a wardrobe item")
def get_item(item_id: int):
    item = db.get_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    return item


@router.put("/{item_id}", response_model=WardrobeItemOut, summary="Update a wardrobe item")
def update_item(item_id: int, update: WardrobeItemUpdate):
    existing = db.get_item(item_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Item not found")
    fields = update.model_dump(exclude_unset=True)
    if not fields:
        return existing
    db.update_item(item_id, fields)
    item = db.get_item(item_id)
    return item


@router.delete("/{item_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a wardrobe item")
def delete_item(item_id: int):
    item = db.get_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    # Remove image file if it exists
    try:
        img_path = Path(item.get("image_path", ""))
        if img_path.exists():
            img_path.unlink()
    except Exception:  # noqa: BLE001
        pass
    deleted = db.delete_item(item_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Item not found")
    return None
