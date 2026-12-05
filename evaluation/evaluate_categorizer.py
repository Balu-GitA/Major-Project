#!/usr/bin/env python
"""Evaluate the CNN categorizer through the same inference path as FastAPI.

Uses ``backend.models.categorizer.Categorizer.predict`` (the wrapper called by
the upload route) on the held-out item split, and reports accuracy, per-class
precision/recall/F1, macro/weighted averages and the confusion matrix.

The script also verifies that held-out items/images do not overlap the
ImageFolder train/val tree, optionally comparing exact image content hashes.

Example:
    .\\.venv\\Scripts\\python.exe evaluation\\evaluate_categorizer.py `
        --checkpoint backend\\checkpoints\\categorizer.pt `
        --output evaluation\\results\\categorizer_test.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.models.categorizer import Categorizer  # noqa: E402

CATEGORIES = ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_hashes(root: Path, split: str) -> dict[str, list[str]]:
    hashes: dict[str, list[str]] = {}
    for file in (root / split).rglob("*.jpg"):
        hashes.setdefault(file_md5(file), []).append(str(file))
    return hashes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", default="datasets/fashion_product/items.jsonl")
    parser.add_argument("--data-root", default="datasets/fashion_product/categorizer")
    parser.add_argument("--checkpoint", default="backend/checkpoints/categorizer.pt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--check-image-hashes", action="store_true")
    parser.add_argument("--output", default="evaluation/results/categorizer_test.json")
    args = parser.parse_args()

    items = load_jsonl(Path(args.items))
    by_split = {name: [r for r in items if r.get("split") == name] for name in ("train", "val", "test")}
    rows = by_split[args.split]
    if args.limit:
        rows = rows[: args.limit]

    split_ids = {name: {str(r["id"]) for r in records} for name, records in by_split.items()}
    overlap = {
        f"{args.split}_{other}": len(split_ids[args.split] & ids)
        for other, ids in split_ids.items()
        if other != args.split
    }

    categorizer = Categorizer(checkpoint_path=Path(args.checkpoint), device=args.device)
    categorizer.load()
    status = categorizer.status()
    if not categorizer.is_loaded():
        raise RuntimeError(f"Checkpoint failed to load: {status.get('error')}")

    y_true: list[str] = []
    y_pred: list[str] = []
    confidences: list[float] = []
    missing: list[str] = []
    for row in rows:
        path = Path(row.get("image_path", ""))
        if not path.exists():
            missing.append(str(path))
            continue
        pred, conf = categorizer.predict(str(path))
        if pred is None:
            missing.append(str(path))
            continue
        y_true.append(row["category"])
        y_pred.append(pred)
        confidences.append(float(conf))

    labels = [c for c in CATEGORIES]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    image_hash_overlap = None
    if args.check_image_hashes:
        test_hashes: dict[str, int] = Counter()
        for row in rows:
            path = Path(row.get("image_path", ""))
            if path.exists():
                test_hashes[file_md5(path)] += 1
        duplicates_within_test = sum(count - 1 for count in test_hashes.values() if count > 1)
        references = {
            split: tree_hashes(Path(args.data_root), split) for split in ("train", "val")
        }
        cross = {
            split: sum(1 for digest in test_hashes if digest in hashes)
            for split, hashes in references.items()
        }
        image_hash_overlap = {
            "test_images": sum(test_hashes.values()),
            "unique_test_hashes": len(test_hashes),
            "duplicates_within_test": duplicates_within_test,
            "test_hashes_also_in_train": cross["train"],
            "test_hashes_also_in_val": cross["val"],
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "device": args.device,
        "split": args.split,
        "checkpoint_status": {
            "loaded": status.get("loaded"),
            "categories": status.get("categories"),
            "class_to_idx": {name: i for i, name in enumerate(status.get("categories", []))},
            "error": status.get("error"),
        },
        "samples_requested": len(rows),
        "samples_scored": len(y_true),
        "missing_images": len(missing),
        "item_id_overlap": overlap,
        "image_hash_overlap": image_hash_overlap,
        "metrics": {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(macro[0]),
            "recall_macro": float(macro[1]),
            "f1_macro": float(macro[2]),
            "precision_weighted": float(weighted[0]),
            "recall_weighted": float(weighted[1]),
            "f1_weighted": float(weighted[2]),
            "mean_confidence": float(np.mean(confidences)),
            "per_class": {
                label: {
                    "precision": float(precision[i]),
                    "recall": float(recall[i]),
                    "f1": float(f1[i]),
                    "support": int(support[i]),
                }
                for i, label in enumerate(labels)
            },
            "confusion_matrix": {
                "labels": labels,
                "matrix": cm.tolist(),
            },
            "classification_report": classification_report(
                y_true, y_pred, labels=labels, zero_division=0, output_dict=True
            ),
        },
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps({
        "checkpoint": report["checkpoint"],
        "samples": report["samples_scored"],
        "accuracy": report["metrics"]["accuracy"],
        "f1_macro": report["metrics"]["f1_macro"],
        "f1_weighted": report["metrics"]["f1_weighted"],
        "item_id_overlap": overlap,
        "image_hash_overlap": image_hash_overlap,
        "per_class": report["metrics"]["per_class"],
        "confusion_matrix": cm.tolist(),
    }, indent=2))
    print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
