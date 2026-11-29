# backend/utils/validation.py
"""Request/image validation helpers (Phase 2)."""

from typing import Optional


def validate_category(category: str) -> Optional[str]:
    allowed = {"Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"}
    if category not in allowed:
        return f"Invalid category '{category}'. Allowed: {sorted(allowed)}"
    return None


def validate_occasion(occasion: str) -> Optional[str]:
    allowed = {"Casual", "Formal", "Party"}
    if occasion not in allowed:
        return f"Invalid occasion '{occasion}'. Allowed: {sorted(allowed)}"
    return None
