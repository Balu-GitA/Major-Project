# training/dataset.py
"""Polyvore Outfits dataset loader (Phase 1).

Loads the official metadata files released with the Maryland Polyvore
dataset (Han et al., ACM MM'17, Apache-2.0). The dataset is NOT bundled in
this repository; see docs/dataset.md for verified download instructions.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from training.categories import (WEARABLE_CATEGORIES, load_category_names,
                                 map_category_id)
from training.image_paths import (build_stem_index, find_image,
                                  image_candidates, tid_from_url)


@dataclass
class OutfitItem:
    item_id: str          # "<set_id>_<index>"
    name: str
    category_id: int
    mapped_category: str
    image_path: Optional[str] = None


@dataclass
class Outfit:
    set_id: str
    items: List[OutfitItem]
    split: str


@dataclass
class FitBQuestion:
    question: List[str]   # item ids (one is blank marker)
    answers: List[str]    # item ids; first is correct
    blank_position: int


@dataclass
class CompatibilitySample:
    label: int            # 1 compatible, 0 incompatible
    items: List[str]


class PolyvoreDataset:
    """Loader for the Polyvore metadata directory."""

    SPLIT_FILES = {
        "train": "train_no_dup.json",
        "valid": "valid_no_dup.json",
        "test": "test_no_dup.json",
    }
    # The official repo README uses these names, but polyvore.tar.gz actually
    # ships the underscore variants below. Accept both to avoid false failures.
    FITB_FILES = ("fill_in_blank_test.json", "fill_in_the_blank_test.json")
    CP_FILES = ("fashion_compatibility_prediction.txt", "fashion-compatibility-prediction.txt")

    def __init__(self, root: str | Path, image_root: Optional[str | Path] = None):
        self.root = Path(root)
        self.image_root = Path(image_root) if image_root else self.root / "images"
        self._category_names: Optional[Dict[int, str]] = None
        self._image_index: Optional[Dict[str, List[Path]]] = None

    @property
    def stem_index(self) -> Dict[str, List[Path]]:
        """Lazily index the image root by filename stem.

        Supports both the official ``images/<set_id>/<index>.jpg`` layout and
        category-folder layouts where the filename stem is the metadata item id
        ``<set_id>_<index>``.
        """
        if self._image_index is None:
            self._image_index = build_stem_index(self.image_root)
        return self._image_index

    def resolve_image(self, item_id: str, image_url: str, set_id: str, index: object) -> Optional[Path]:
        """Resolve one item image path from metadata and the configured root."""
        candidates = image_candidates(self.image_root, item_id, image_url, set_id, str(index))
        keys = [item_id, tid_from_url(image_url), str(index)]
        return find_image(candidates, self.stem_index, keys)

    def _require(self, filename: str) -> Path:
        path = self.root / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset file '{path}' not found. See docs/dataset.md for "
                "download instructions."
            )
        return path

    def _require_any(self, filenames: tuple[str, ...]) -> Path:
        for filename in filenames:
            path = self.root / filename
            if path.exists():
                return path
        joined = " or ".join(str(self.root / name) for name in filenames)
        raise FileNotFoundError(
            f"Dataset file not found: {joined}. See docs/dataset.md for "
            "download instructions."
        )

    @property
    def category_names(self) -> Dict[int, str]:
        if self._category_names is None:
            self._category_names = load_category_names(self.root / "category_id.txt")
        return self._category_names

    def load_split(self, split: str) -> List[Outfit]:
        """Load one of train/valid/test (non-disjoint outfit splits)."""
        if split not in self.SPLIT_FILES:
            raise ValueError(f"Unknown split '{split}'. Choose from {list(self.SPLIT_FILES)}")
        data = json.loads(self._require(self.SPLIT_FILES[split]).read_text(encoding="utf-8"))
        outfits: List[Outfit] = []
        for raw in data:
            set_id = str(raw.get("set_id", ""))
            items: List[OutfitItem] = []
            for it in raw.get("items", []):
                cid = int(it.get("categoryid", 0) or 0)
                mapped = map_category_id(cid, self.category_names)
                if mapped == "Skip":
                    continue
                idx = it.get("index", "")
                item_id = f"{set_id}_{idx}"
                image_url = str(it.get("image", ""))
                resolved = self.resolve_image(item_id, image_url, set_id, idx)
                items.append(
                    OutfitItem(
                        item_id=item_id,
                        name=str(it.get("name", "")),
                        category_id=cid,
                        mapped_category=mapped,
                        image_path=str(resolved) if resolved else None,
                    )
                )
            if items:
                outfits.append(Outfit(set_id=set_id, items=items, split=split))
        return outfits

    def load_all_splits(self) -> Dict[str, List[Outfit]]:
        return {split: self.load_split(split) for split in self.SPLIT_FILES}

    def load_fitb(self) -> List[FitBQuestion]:
        path = self._require_any(self.FITB_FILES)
        data = json.loads(path.read_text(encoding="utf-8"))
        return [
            FitBQuestion(
                question=list(q.get("question", [])),
                answers=list(q.get("answers", [])),
                blank_position=int(q.get("blank_position", 0)),
            )
            for q in data
        ]

    def load_cp(self) -> List[CompatibilitySample]:
        samples: List[CompatibilitySample] = []
        for line in self._require_any(self.CP_FILES).read_text(
            encoding="utf-8"
        ).splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                label = int(parts[0])
            except ValueError:
                continue
            samples.append(CompatibilitySample(label=label, items=parts[1:]))
        return samples

    def item_ids(self, split: str) -> Iterator[str]:
        for outfit in self.load_split(split):
            for item in outfit.items:
                yield item.item_id
