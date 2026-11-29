# backend/utils/occasion_filter.py
"""Occasion-based filtering rules (Phase 7).

Filters/reranks outfits by occasion (Casual/Formal/Party) using item
formality tags and category composition. Rules are deterministic and
explainable.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

SUPPORTED_OCCASIONS = ["Casual", "Formal", "Party"]

# Formality compatibility: occasion -> allowed/bonus tags
_OCCASION_FORMALITY = {
    "Casual": {"casual", "party", "formal", None, ""},
    "Formal": {"formal", "casual", None, ""},  # casual allowed but lower score
    "Party": {"party", "casual", "formal", None, ""},
}


def is_supported_occasion(occasion: str) -> bool:
    return occasion in SUPPORTED_OCCASIONS


def occasion_score(items: List[dict], occasion: str) -> Tuple[float, str]:
    """Return (0-1 score adjustment, explanation) for how well items fit occasion."""
    if not items:
        return 0.0, "No items"
    tags = [(it.get("formality_tag") or "").lower() or None for it in items]
    allowed = _OCCASION_FORMALITY.get(occasion, _OCCASION_FORMALITY["Casual"])

    # Hard filter: Formal occasion discourages strongly casual-only mismatch? Keep soft.
    score = 0.0
    reasons = []
    for t in tags:
        if t in allowed:
            score += 1.0
        if occasion == "Formal" and t == "formal":
            score += 0.5
            reasons.append("formal item")
        if occasion == "Party" and t == "party":
            score += 0.4
            reasons.append("party item")
        if occasion == "Casual" and t == "casual":
            score += 0.2
    norm = score / (len(tags) * 1.5)
    norm = max(0.0, min(1.0, norm))
    if not reasons:
        reasons.append(f"fits {occasion.lower()} context")
    return norm, ", ".join(sorted(set(reasons)))


def filter_by_occasion(candidates: List[Dict], occasion: str) -> List[Dict]:
    """Annotate candidates with occasion score; keep all, rank later uses it."""
    for c in candidates:
        s, why = occasion_score(c.get("items", []), occasion)
        c["occasion_score"] = s
        c["occasion_reason"] = why
    return candidates
