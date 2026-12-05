# backend/utils/occasion_filter.py
"""Occasion-based filtering and soft reranking rules (Phase 7+).

Applies category-aware formality constraints and deterministic occasion scoring
for Casual, Formal, and Party. When zero candidates satisfy the strict
formality constraint, gracefully falls back to all candidates with an explicit
fallback note so wardrobe coverage is never broken.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

SUPPORTED_OCCASIONS = ["Casual", "Formal", "Party"]

_PRIMARY_CATEGORIES = {"Tops", "Bottoms", "Outerwear", "Shoes"}

_DISALLOWED_TAGS = {
    "Formal": {"party"},
    "Party": set(),
    "Casual": set(),
}

_PREFERRED_TAG = {
    "Casual": "casual",
    "Formal": "formal",
    "Party": "party",
}


def is_supported_occasion(occasion: str) -> bool:
    return occasion in SUPPORTED_OCCASIONS


def count_occasion_violations(items: List[dict], occasion: str) -> int:
    """Count items whose formality tag violates the occasion constraint."""
    disallowed = _DISALLOWED_TAGS.get(occasion, set())
    if not disallowed:
        return 0
    violations = 0
    for it in items:
        tag = (it.get("formality_tag") or "").strip().lower()
        cat = it.get("category", "")
        if tag in disallowed and (cat in _PRIMARY_CATEGORIES or tag == "party"):
            violations += 1
    return violations


def occasion_score(items: List[dict], occasion: str) -> Tuple[float, str]:
    """Return (0-1 score, explanation) for how well items fit the occasion."""
    if not items:
        return 0.0, "No items"

    preferred = _PREFERRED_TAG.get(occasion, "casual")
    disallowed = _DISALLOWED_TAGS.get(occasion, set())

    score = 0.0
    reasons: List[str] = []
    for it in items:
        tag = (it.get("formality_tag") or "").strip().lower() or None
        cat = it.get("category", "")
        weight = 1.2 if cat in _PRIMARY_CATEGORIES else 0.8

        if tag == preferred:
            score += 1.5 * weight
            reasons.append(f"{preferred} item")
        elif tag in disallowed:
            score += 0.0
            reasons.append(f"{tag} mismatch")
        elif tag is None or tag == "all-occasion":
            score += 0.75 * weight
        elif occasion == "Casual" and tag == "formal":
            score += 0.75 * weight
        elif occasion == "Party" and tag == "formal":
            score += 1.0 * weight
            reasons.append("formal-for-party item")
        else:
            # e.g., casual item in Formal/Party
            score += 0.25 * weight

    max_possible = sum(
        1.5 * (1.2 if it.get("category", "") in _PRIMARY_CATEGORIES else 0.8)
        for it in items
    )
    norm = score / max(max_possible, 1e-6)
    norm = max(0.0, min(1.0, norm))
    if not reasons:
        reasons.append(f"fits {occasion.lower()} context")
    return norm, ", ".join(sorted(set(reasons)))


def filter_by_occasion(
    candidates: List[Dict],
    occasion: str,
    strict_fallback: bool = True,
) -> List[Dict]:
    """Annotate candidates with occasion score and filter violations with graceful fallback."""
    for c in candidates:
        items = c.get("items", [])
        s, why = occasion_score(items, occasion)
        c["occasion_score"] = s
        c["occasion_reason"] = why
        c["occasion_violations"] = count_occasion_violations(items, occasion)

    if not strict_fallback or not candidates:
        return candidates

    compliant = [c for c in candidates if c["occasion_violations"] == 0]
    if compliant:
        return compliant

    for c in candidates:
        c["occasion_reason"] = f"{c['occasion_reason']}; fallback (no strict {occasion.lower()} items)"
    return candidates
