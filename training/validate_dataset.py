"""Validate downloaded Polyvore metadata and (optionally) item images.

Checks:
- required metadata/split files exist (accepts official README names and the
  names actually shipped in polyvore.tar.gz)
- JSON/TXT files parse and splits are disjoint (no item leakage)
- category IDs resolve through category_id.txt and map to the five wearable
  classes, `Other`, or `Skip`
- FITB/CP references resolve to item IDs from the splits
- item images exist and are decodable when an image root is supplied

No metrics are fabricated. When Kaggle images are absent, image validation is
explicitly recorded as SKIPPED, not PASSED.

Usage:
    python training/validate_dataset.py --root datasets/polyvore
    python training/validate_dataset.py --root datasets/polyvore --require-images --strict
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from PIL import Image

from training.categories import WEARABLE_CATEGORIES, load_category_names, map_category_id
from training.dataset import PolyvoreDataset

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _set_of(item_id: str) -> str:
    return item_id.rsplit("_", 1)[0] if "_" in item_id else item_id


def _tid_from_url(url: str) -> Optional[str]:
    try:
        values = parse_qs(urlparse(url).query).get("tid")
        return values[0] if values else None
    except Exception:  # noqa: BLE001 - malformed URL should not abort validation
        return None


def _image_candidates(
    image_root: Path, item_id: str, image_url: str, set_id: str, index: object
) -> List[Path]:
    tid = _tid_from_url(image_url)
    names = [f"{item_id}.jpg", f"{item_id}.jpeg", f"{item_id}.png"]
    if tid:
        names.extend([f"{tid}.jpg", f"{tid}.jpeg", f"{tid}.png"])
    if index not in (None, ""):
        names.extend([f"{index}.jpg", f"{index}.jpeg", f"{index}.png"])

    candidates: List[Path] = []
    for name in names:
        candidates.append(image_root / name)
        candidates.append(image_root / set_id / name)
    # de-duplicate while preserving order
    seen = set()
    unique = []
    for path in candidates:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _build_stem_index(image_root: Path) -> Dict[str, List[Path]]:
    index: Dict[str, List[Path]] = {}
    if not image_root.exists():
        return index
    for path in image_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            index.setdefault(path.stem, []).append(path)
    return index


def _find_image(
    candidates: Iterable[Path], stem_index: Dict[str, List[Path]], keys: Iterable[str]
) -> Optional[Path]:
    for path in candidates:
        if path.exists():
            return path
    for key in keys:
        for path in stem_index.get(key, []):
            if path.exists():
                return path
    return None


def _verify_image(path: Path) -> Optional[str]:
    try:
        with Image.open(path) as img:
            img.verify()
        return None
    except Exception as exc:  # noqa: BLE001 - report corrupt image, do not crash
        return f"{exc}"


def validate(root: Path, images: Optional[Path], strict: bool) -> dict:
    dataset = PolyvoreDataset(root, images or root / "images")
    category_names = load_category_names(root / "category_id.txt")
    errors: List[str] = []
    warnings: List[str] = []

    metadata_files: Dict[str, str] = {}
    for label, candidates in (
        ("category_id.txt", ("category_id.txt",)),
        ("train", dataset.SPLIT_FILES["train"]),
        ("valid", dataset.SPLIT_FILES["valid"]),
        ("test", dataset.SPLIT_FILES["test"]),
        ("fitb", dataset.FITB_FILES),
        ("cp", dataset.CP_FILES),
    ):
        names = (candidates,) if isinstance(candidates, str) else tuple(candidates)
        found = next((name for name in names if (root / name).exists()), None)
        if found:
            metadata_files[label] = found
            if found != names[0]:
                warnings.append(f"{label}: used alternate filename '{found}' (also accepted)")
        else:
            errors.append(f"{label}: none of {names} found under {root}")

    splits = dataset.load_all_splits()
    known_items: Dict[str, Tuple[str, str, str, str]] = {}
    duplicate_items: List[dict] = []
    duplicate_sets: List[dict] = []
    category_counts: Counter[str] = Counter()
    unknown_category_ids: Counter[int] = Counter()
    expected_images = 0

    for split, outfits in splits.items():
        seen_sets: Dict[str, str] = {}
        for outfit in outfits:
            prior_split = seen_sets.get(outfit.set_id)
            if prior_split and prior_split != split:
                duplicate_sets.append({"set_id": outfit.set_id, "splits": [prior_split, split]})
            seen_sets[outfit.set_id] = split

            for item in outfit.items:
                expected_images += 1
                prior = known_items.get(item.item_id)
                if prior and prior[0] != split:
                    duplicate_items.append({"item_id": item.item_id, "splits": [prior[0], split]})
                else:
                    known_items[item.item_id] = (
                        split,
                        outfit.set_id,
                        str(item.image_path or ""),
                        str(getattr(item, "index", "")),
                    )
                category_counts[item.mapped_category] += 1
                if item.category_id not in category_names:
                    unknown_category_ids[item.category_id] += 1

    # Recover original index/image URL from the split JSON for image resolution.
    raw_items: Dict[str, Tuple[str, str]] = {}
    for split, filename in dataset.SPLIT_FILES.items():
        payload = json.loads(dataset._require(filename).read_text(encoding="utf-8"))
        for outfit in payload:
            set_id = str(outfit.get("set_id", ""))
            for item in outfit.get("items", []):
                item_id = f"{set_id}_{item.get('index', '')}"
                raw_items[item_id] = (str(item.get("image", "")), str(item.get("index", "")))

    fitb = dataset.load_fitb()
    fitb_unknown_refs = sorted(
        {ref for q in fitb for ref in [*q.question, *q.answers] if ref and ref not in known_items}
    )
    # Polyvore uses a 1-based position in the original outfit; the question
    # list has that item removed, so the valid range is 1..len(question)+1.
    fitb_bad_blank = [
        {"index": i, "blank_position": q.blank_position, "question_len": len(q.question)}
        for i, q in enumerate(fitb)
        if not (1 <= q.blank_position <= len(q.question) + 1)
    ]
    fitb_wrong_set = 0
    for q in fitb:
        if not q.question or not q.answers:
            fitb_wrong_set += 1
            continue
        if _set_of(q.answers[0]) != _set_of(q.question[0]):
            fitb_wrong_set += 1

    cp = dataset.load_cp()
    cp_unknown_refs = sorted({ref for sample in cp for ref in sample.items if ref not in known_items})
    cp_label_counts = Counter(str(sample.label) for sample in cp)

    if duplicate_items:
        errors.append(f"item leakage across splits: {len(duplicate_items)} item IDs")
    if duplicate_sets:
        errors.append(f"set leakage across splits: {len(duplicate_sets)} set IDs")
    if fitb_bad_blank:
        errors.append(f"FITB blank_position out of range: {len(fitb_bad_blank)} questions")
    if fitb_wrong_set:
        errors.append(f"FITB first answer is not from the question set: {fitb_wrong_set} questions")
    if fitb_unknown_refs:
        (errors if strict else warnings).append(
            f"FITB references unknown item IDs: {len(fitb_unknown_refs)}"
        )
    if cp_unknown_refs:
        (errors if strict else warnings).append(
            f"CP references unknown item IDs: {len(cp_unknown_refs)}"
        )
    if unknown_category_ids:
        warnings.append(
            f"{sum(unknown_category_ids.values())} items use category IDs missing from category_id.txt"
        )

    image_root = dataset.image_root
    image_status = "SKIPPED_NO_IMAGE_ROOT"
    image_summary = {
        "status": image_status,
        "image_root": str(image_root),
        "expected_items": expected_images,
        "found": 0,
        "missing": 0,
        "corrupted": 0,
        "missing_examples": [],
        "corrupt_examples": [],
    }
    if not image_root.exists():
        warnings.append(f"images directory not found: {image_root}; image integrity not verified")
    else:
        image_status = "CHECKED"
        stem_index = _build_stem_index(image_root)
        for item_id, (_split, set_id, _unused, _idx) in known_items.items():
            image_url, index = raw_items.get(item_id, ("", ""))
            candidates = _image_candidates(image_root, item_id, image_url, set_id, index)
            found = _find_image(candidates, stem_index, [item_id, _tid_from_url(image_url), index])
            if found is None:
                image_summary["missing"] += 1
                if len(image_summary["missing_examples"]) < 20:
                    image_summary["missing_examples"].append(item_id)
                continue
            image_summary["found"] += 1
            problem = _verify_image(found)
            if problem:
                image_summary["corrupted"] += 1
                if len(image_summary["corrupt_examples"]) < 20:
                    image_summary["corrupt_examples"].append({"item_id": item_id, "path": str(found), "error": problem})
        image_summary["status"] = image_status
        if image_summary["missing"]:
            (errors if strict else warnings).append(
                f"missing item images: {image_summary['missing']}/{expected_images}"
            )
        if image_summary["corrupted"]:
            errors.append(f"corrupt item images: {image_summary['corrupted']}")

    status = "PASSED" if not errors else "FAILED"
    if image_summary["status"] == "SKIPPED_NO_IMAGE_ROOT" and status == "PASSED":
        status = "METADATA_ONLY"

    return {
        "status": status,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "metadata_files": metadata_files,
        "split_counts": {
            split: {
                "outfits": len(outfits),
                "items": sum(len(outfit.items) for outfit in outfits),
            }
            for split, outfits in splits.items()
        },
        "category_mapping": {
            "known_category_ids": len(category_names),
            "counts": {key: category_counts.get(key, 0) for key in [*WEARABLE_CATEGORIES, "Other", "Skip"]},
            "unknown_category_ids": dict(unknown_category_ids),
        },
        "fitb": {
            "questions": len(fitb),
            "unknown_references": len(fitb_unknown_refs),
            "bad_blank_position": len(fitb_bad_blank),
            "wrong_answer_set": fitb_wrong_set,
        },
        "compatibility": {
            "samples": len(cp),
            "label_counts": dict(cp_label_counts),
            "unknown_references": len(cp_unknown_refs),
        },
        "leakage": {
            "duplicate_item_ids": len(duplicate_items),
            "duplicate_set_ids": len(duplicate_sets),
        },
        "images": image_summary,
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="datasets/polyvore")
    parser.add_argument("--images", default=None, help="Image root (default: <root>/images)")
    parser.add_argument("--strict", action="store_true", help="Treat unresolved FITB/CP refs and missing images as errors")
    parser.add_argument("--require-images", action="store_true", help="Fail when the image root is absent")
    parser.add_argument("--output", default=None, help="Optional JSON report path")
    args = parser.parse_args()

    root = Path(args.root)
    images = Path(args.images) if args.images else None
    report = validate(root, images, args.strict)

    if args.require_images and report["images"]["status"] == "SKIPPED_NO_IMAGE_ROOT":
        report["status"] = "FAILED"
        report["errors"].append(f"--require-images set but images directory not found: {report['images']['image_root']}")

    text = json.dumps(report, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["status"] in {"PASSED", "METADATA_ONLY"} else 2


if __name__ == "__main__":
    sys.exit(main())
