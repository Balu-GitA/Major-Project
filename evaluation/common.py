# evaluation/common.py
"""Shared helpers for real offline evaluations.

Builds item-id -> category and item-id -> embedding maps from Polyvore metadata,
the configured image root, and CLIP embeddings extracted offline. Folder names
are mapped with the project's generic category rule, so any image layout with
category folders works without dataset-specific hardcoding.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from training.categories import load_category_names, map_category_id, map_category_name
from training.dataset import PolyvoreDataset


def load_embeddings(path: Path) -> Dict[str, np.ndarray]:
    result: Dict[str, np.ndarray] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        vec = np.frombuffer(base64.b64decode(rec["embedding_b64"]), dtype=np.float32)
        result[str(rec["id"])] = vec
    return result


def build_category_map(metadata_root: Path, image_root: Path) -> Dict[str, str]:
    """Map item ids to project categories from metadata and folder names."""
    categories: Dict[str, str] = {}
    names = load_category_names(Path(metadata_root) / "category_id.txt")
    dataset = PolyvoreDataset(metadata_root, image_root)
    for split in dataset.SPLIT_FILES:
        for outfit in dataset.load_split(split):
            for item in outfit.items:
                if item.mapped_category != "Skip":
                    categories[item.item_id] = item.mapped_category

    # Folder names supply categories for out-of-split distractor items.
    if image_root.exists():
        for folder in image_root.iterdir():
            if not folder.is_dir():
                continue
            mapped = map_category_name(folder.name)
            if mapped in {"Skip", "Other"}:
                continue
            for path in folder.iterdir():
                if path.is_file():
                    categories.setdefault(path.stem, mapped)
    return categories


def score_outfit(model, emb_map: Dict[str, np.ndarray], cat_map: Dict[str, str], ids):
    """Return a model score for an outfit, or None when inputs are incomplete."""
    embs = [emb_map.get(str(item_id)) for item_id in ids]
    if any(e is None for e in embs):
        return None
    cats = [cat_map.get(str(item_id), "Other") for item_id in ids]
    return model.score_outfit(embs, cats)


def load_checkpoint_model(checkpoint: Path, device: str):
    from backend.models.compatibility import CompatibilityModel

    wrapper = CompatibilityModel(str(checkpoint), device=device)
    wrapper.load()
    if not wrapper.is_loaded():
        raise RuntimeError(f"Checkpoint could not be loaded: {checkpoint}; error={wrapper.load_error}")
    return wrapper
