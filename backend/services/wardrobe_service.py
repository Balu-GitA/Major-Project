# backend/services/wardrobe_service.py
"""Wardrobe business logic (Phase 2/3)."""

from typing import List, Optional

from backend.database import db


class WardrobeService:
    def list_items(self, category: Optional[str] = None) -> List[dict]:
        return db.get_items(category=category)

    def get_item(self, item_id: int) -> Optional[dict]:
        return db.get_item(item_id)

    def count(self) -> int:
        return db.item_count()


wardrobe_service = WardrobeService()
