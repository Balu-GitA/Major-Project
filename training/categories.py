# training/categories.py
"""Clothing category mapping for the Polyvore dataset.

Polyvore `categoryid` values are mapped to the project's five wearable
categories using keyword rules over the category names in `category_id.txt`.
Non-wearable categories are dropped; unmapped wearable items are kept as
`Other` for compatibility modeling but excluded from outfit generation.
"""

from pathlib import Path
from typing import Dict, Optional

WEARABLE_CATEGORIES = ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"]

# Ordered most-specific-first; first matching rule wins.
_KEYWORDS = [
    ("Shoes", ("shoe", "sneaker", "boot", "heel", "sandal", "flat", "loafer", "slipper", "pump", "wedge")),
    ("Outerwear", ("jacket", "coat", "blazer", "cardigan", "hoodie", "parka", "trench", "anorak", "vest")),
    ("Bottoms", ("pant", "jean", "skirt", "short", "trouser", "legging", "jegging", "culotte", "sweatpant")),
    ("Tops", ("top", "shirt", "tee", "t-shirt", "blouse", "sweater", "pullover", "tank", "camisole", "jumpsuit", "dress")),
    ("Accessories", ("bag", "jewel", "necklace", "earring", "ring", "bracelet", "hat", "cap", "scarf", "belt", "sunglass", "watch", "glove", "sock", "purse", "wallet", "hair")),
]

_NON_WEARABLE = ("background", "text", "decoration", "logo", "sticker", "wallpaper", "frame", "unknown")


def load_category_names(path: str | Path) -> Dict[int, str]:
    """Parse `category_id.txt` into {id: name}.

    The file format from the source dataset is one entry per line; common
    forms are `id name` or `name id`. We accept either.
    """
    names: Dict[int, str] = {}
    p = Path(path)
    if not p.exists():
        return names
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        first, second = parts[0], parts[1]
        try:
            cid = int(first)
            name = " ".join(parts[1:])
        except ValueError:
            try:
                cid = int(second)
                name = " ".join(parts[:-1])
            except ValueError:
                continue
        names[cid] = name.strip()
    return names


def map_category_name(name: str) -> str:
    """Map a free-text category name to one of the five wearable categories.

    Returns `Other` for wearable-but-unmapped, `Skip` for non-wearable.
    """
    if not name:
        return "Other"
    lowered = name.lower()
    if any(k in lowered for k in _NON_WEARABLE):
        return "Skip"
    for mapped, keywords in _KEYWORDS:
        if any(k in lowered for k in keywords):
            return mapped
    return "Other"


def map_category_id(category_id: int, names: Dict[int, str]) -> str:
    """Map a Polyvore categoryid using the loaded name table."""
    return map_category_name(names.get(category_id, ""))
