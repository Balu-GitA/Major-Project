#!/usr/bin/env python
"""Regroup item splits by image content hash and rebuild the categorizer tree.

Why: the catalog contains byte-identical products under different ids. The
original ``split_for(item_id)`` hashing therefore placed exact duplicates in
different splits (64 test images were byte-identical to training images). This
script assigns every image *content hash* to one split, so identical images can
never straddle train/val/test.

It operates in place on an existing prepared catalog (no re-download):

1. Read ``items.jsonl``.
2. Compute the md5 of every image (or reuse ``image_md5`` when present).
3. Reassign ``split`` deterministically from ``sha256(seed:md5)`` (80/10/10).
4. Optionally rewrite ``items.jsonl`` and ``summary.json``.
5. Optionally clear and rebuild ``categorizer/{train,val}`` with hard links.
6. Write a leakage audit showing hash groups spanning splits before and after.

Run the compatibility pseudo-outfit builder afterwards, then retrain the models.

Example:
    .\\.venv\\Scripts\\python.exe training\\regroup_splits_by_image.py --apply
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_fashion_products import CATEGORIES, link_or_copy  # noqa: E402


def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_for_hash(content_hash: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{content_hash}".encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def spanning_groups(rows: List[dict]) -> dict:
    by_hash: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        by_hash[row["image_md5"]].append(row)
    spanning = [group for group in by_hash.values() if len({r["split"] for r in group}) > 1]
    return {
        "unique_image_hashes": len(by_hash),
        "duplicate_groups": sum(1 for group in by_hash.values() if len(group) > 1),
        "extra_duplicate_items": sum(len(group) - 1 for group in by_hash.values()),
        "groups_spanning_splits": len(spanning),
        "items_in_spanning_groups": sum(len(group) for group in spanning),
    }


def rebuild_tree(items: List[dict], out_root: Path, max_per_class: int, seed: int) -> dict:
    tree = out_root / "categorizer"
    for split in ("train", "val"):
        target = tree / split
        if target.exists():
            shutil.rmtree(target)
    rng = random.Random(seed)
    by_split_cat: Dict[str, Dict[str, List[dict]]] = {
        split: defaultdict(list) for split in ("train", "val")
    }
    for item in items:
        if item["split"] in by_split_cat:
            by_split_cat[item["split"]][item["category"]].append(item)
    counts: Dict[str, Dict[str, int]] = {}
    for split, cats in by_split_cat.items():
        counts[split] = {}
        for category in CATEGORIES:
            pool = list(cats.get(category, []))
            rng.shuffle(pool)
            if max_per_class and len(pool) > max_per_class:
                pool = pool[:max_per_class]
            counts[split][category] = len(pool)
            for item in pool:
                link_or_copy(Path(item["image_path"]), tree / split / category / f"{item['id']}.jpg")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default="datasets/fashion_product")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-per-class", type=int, default=5000)
    parser.add_argument("--apply", action="store_true", help="Write changes (default: dry run)")
    parser.add_argument("--no-tree", action="store_true", help="Skip ImageFolder rebuild")
    args = parser.parse_args()

    root = Path(args.dataset_root)
    items_path = root / "items.jsonl"
    rows = load_jsonl(items_path)
    if not rows:
        raise SystemExit(f"No items in {items_path}")

    missing_hash = 0
    for row in rows:
        if not row.get("image_md5"):
            path = Path(row["image_path"])
            if not path.exists():
                raise SystemExit(f"Missing image: {path}")
            row["image_md5"] = file_md5(path)
            missing_hash += 1

    before = spanning_groups(rows)
    counts_before = dict(Counter(row["split"] for row in rows))

    for row in rows:
        row["split"] = split_for_hash(row["image_md5"], args.seed)

    after = spanning_groups(rows)
    counts_after = dict(Counter(row["split"] for row in rows))

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(root),
        "seed": args.seed,
        "hashes_computed": missing_hash,
        "split_counts_before": counts_before,
        "split_counts_after": counts_after,
        "leakage_before": before,
        "leakage_after": after,
    }

    print(json.dumps(audit, indent=2))

    if not args.apply:
        print("\nDry run. Re-run with --apply to rewrite items.jsonl and rebuild the tree.")
        return 0

    items_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    summary_path = root / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["splits"] = counts_after
        summary["split_regrouped_at"] = audit["generated_at"]
        summary["split_regroup_reason"] = "image content hash dedupe (prevents duplicate images crossing splits)"
        if not args.no_tree:
            summary["categorizer_imagefolder"] = rebuild_tree(
                rows, root, args.max_per_class, args.seed
            )
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    audit_path = root / "split_dedupe_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\nWrote {items_path}\nWrote {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
