# training/image_paths.py
"""Shared image-path resolution for Polyvore metadata and external image sets.

The official Maryland archive stores images under ``images/<set_id>/<index>.jpg``.
Some image sets store the same ``<set_id>_<index>.jpg`` files in category
folders. Resolving by filename stem lets both layouts work without copying data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional
from urllib.parse import parse_qs, urlparse

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def tid_from_url(url: str) -> Optional[str]:
    """Extract the original Polyvore ``tid`` query parameter, if present."""
    try:
        values = parse_qs(urlparse(url).query).get("tid")
        return values[0] if values else None
    except Exception:  # noqa: BLE001 - malformed URL should not abort validation
        return None


def image_candidates(
    image_root: Path, item_id: str, image_url: str, set_id: str, index: object
) -> List[Path]:
    """Return deterministic candidate paths for one metadata item."""
    tid = tid_from_url(image_url)
    names = [f"{item_id}.jpg", f"{item_id}.jpeg", f"{item_id}.png"]
    if tid:
        names.extend([f"{tid}.jpg", f"{tid}.jpeg", f"{tid}.png"])
    if index not in (None, ""):
        names.extend([f"{index}.jpg", f"{index}.jpeg", f"{index}.png"])

    candidates: List[Path] = []
    for name in names:
        candidates.append(image_root / name)
        candidates.append(image_root / set_id / name)
    seen = set()
    unique: List[Path] = []
    for path in candidates:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def build_stem_index(image_root: Path) -> Dict[str, List[Path]]:
    """Index all image files in ``image_root`` by filename stem."""
    index: Dict[str, List[Path]] = {}
    if not image_root.exists():
        return index
    for path in image_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            index.setdefault(path.stem, []).append(path)
    return index


def find_image(
    candidates: Iterable[Path], stem_index: Dict[str, List[Path]], keys: Iterable[str]
) -> Optional[Path]:
    """Prefer explicit candidate paths, then fall back to the stem index."""
    for path in candidates:
        if path.exists():
            return path
    for key in keys:
        for path in stem_index.get(str(key), []):
            if path.exists():
                return path
    return None
