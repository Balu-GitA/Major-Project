# backend/routes/wardrobe.py
"""Wardrobe CRUD endpoints (Phase 2)."""

import hashlib
import shutil
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from PIL import Image

from backend.config import settings
from backend.database import db
from backend.schemas import WardrobeItemOut, WardrobeItemUpdate
from backend.utils.preprocessing import dominant_color, public_image_url
from backend.utils.validation import validate_category

router = APIRouter()

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_FILE_SIZE_BYTES = 8 * 1024 * 1024  # 8 MB


def _validate_extension(file: UploadFile) -> str:
    """Validate the uploaded filename extension. Returns the suffix."""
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
    return suffix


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
    suffix = _validate_extension(file)
    if confidence is not None and not 0.0 <= confidence <= 1.0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="confidence must be between 0 and 1",
        )
    chosen_category = category or "uncategorized"
    if chosen_category != "uncategorized":
        error = validate_category(chosen_category)
        if error:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=error)

    content = await file.read()
    try:
        file.file.close()
    finally:
        pass

    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file.")
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File too large (> {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB).",
        )

    # Content hash for duplicate detection.
    image_hash = hashlib.sha256(content).hexdigest()
    existing = db.get_item_by_hash(image_hash)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": "This image is already in your wardrobe.",
                "item_id": existing["id"],
            },
        )

    # Verify the bytes are actually a readable image before storing.
    from io import BytesIO

    try:
        with Image.open(BytesIO(content)) as probe:
            probe.verify()
    except Exception:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid image.",
        )

    # Path traversal prevention: generate an opaque UUID filename.
    settings.wardrobe_image_dir.mkdir(parents=True, exist_ok=True)
    dest = settings.wardrobe_image_dir / f"{uuid.uuid4().hex}{suffix}"
    try:
        dest.write_bytes(content)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save image: {exc}",
        )

    if color_metadata is None:
        try:
            color_metadata = dominant_color(str(dest))
        except Exception:  # noqa: BLE001
            color_metadata = None

    # Phase 4: auto-categorize when no user category was provided and a trained
    # checkpoint is loaded. We never present ImageNet-only predictions as valid.
    if category is None:
        try:
            from backend.models.categorizer import categorizer

            pred_cat, pred_conf = categorizer.predict(str(dest))
            if pred_cat is not None:
                chosen_category = pred_cat
                confidence = pred_conf
        except Exception:  # noqa: BLE001
            pass

    # Phase 5: generate CLIP embedding (best-effort; stored if available).
    embedding = None
    try:
        from backend.models.embedder import embedder

        embedding = embedder.embed(str(dest))
    except Exception:  # noqa: BLE001
        embedding = None

    item_id = db.add_item(
        image_path=str(dest),
        category=chosen_category,
        confidence=confidence,
        color_metadata=color_metadata,
        formality_tag=formality_tag,
        season_tag=season_tag,
        embedding=embedding,
        image_hash=image_hash,
    )
    item = db.get_item(item_id)
    if not item:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Item saved but could not be retrieved.",
        )
    item["image_url"] = public_image_url(item.get("image_path"))
    return item


@router.get("/", response_model=List[WardrobeItemOut], summary="List wardrobe items")
def list_items(category: Optional[str] = None):
    if category is not None:
        error = validate_category(category)
        if error:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=error)
    items = db.get_items(category=category)
    for it in items:
        it['image_url'] = public_image_url(it.get('image_path'))
    return items


@router.get("/{item_id}", response_model=WardrobeItemOut, summary="Get a wardrobe item")
def get_item(item_id: int):
    item = db.get_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    item['image_url'] = public_image_url(item.get('image_path'))
    return item


@router.put("/{item_id}", response_model=WardrobeItemOut, summary="Update a wardrobe item")
def update_item(item_id: int, update: WardrobeItemUpdate):
    existing = db.get_item(item_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Item not found")
    fields = update.model_dump(exclude_unset=True)
    if "category" in fields and fields["category"] is not None:
        error = validate_category(fields["category"])
        if error:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=error)
    if not fields:
        return existing
    db.update_item(item_id, fields)
    item = db.get_item(item_id)
    if item:
        item['image_url'] = public_image_url(item.get('image_path'))
    return item


@router.delete(
    "/{item_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a wardrobe item"
)
def delete_item(item_id: int):
    item = db.get_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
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
