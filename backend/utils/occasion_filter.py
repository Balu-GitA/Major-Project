# backend/utils/occasion_filter.py
"""Occasion-based filtering rules (Phase 7).

Placeholder stub. Real implementation: filter/re-rank outfits by occasion
(Casual/Formal/Party) using item formality tags.
"""

from typing import List


SUPPORTED_OCCASIONS = ["Casual", "Formal", "Party"]


def is_supported_occasion(occasion: str) -> bool:
    return occasion in SUPPORTED_OCCASIONS


def filter_by_occasion(items: List[dict], occasion: str) -> List[dict]:
    """Return items suitable for the occasion (placeholder: pass-through)."""
    return items
