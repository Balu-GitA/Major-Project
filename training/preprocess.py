# training/preprocess.py
"""Dataset preprocessing (Phase 1).

Cleans/validates images, verifies train/val/test item disjointness (data
leakage prevention), and generates positive/negative outfit samples for
compatibility training. All outputs are written to `datasets/processed/`
(runtime, gitignored) as JSONL.
"""

import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from PIL import Image

from training.categories import WEARABLE_CATEGORIES
from training.dataset import Outfit, PolyvoreDataset

OUTPUT_DIR = Path("datasets/processed")
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)


def clean_outfits(outfits: Sequence[Outfit]) -> Tuple[List[Outfit], int]:
    """Drop outfits with no wearable item or unreadable available images.

    Returns (cleaned outfits, number removed). Images are only checked when a
    local path exists; missing local images are logged by the caller.
    """
    cleaned: List[Outfit] = []
    removed = 0
    for outfit in outfits:
        wearable = [
            it for it in outfit.items if it.mapped_category in WEARABLE_CATEGORIES
        ]
        if not wearable:
            removed += 1
            continue
        for it in wearable:
            if it.image_path and Path(it.image_path).exists():
                try:
                    with Image.open(it.image_path) as img:
                        img.verify()
                except Exception:  # noqa: BLE001 - corrupt image
                    it.image_path = None
        cleaned.append(Outfit(set_id=outfit.set_id, items=wearable, split=outfit.split))
    return cleaned, removed


def item_distribution(outfits: Iterable[Outfit]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for outfit in outfits:
        for item in outfit.items:
            counts[item.mapped_category] += 1
    return dict(counts)


def check_no_leakage(splits: Dict[str, List[Outfit]]) -> None:
    """Raise ValueError if an item id appears in more than one split."""
    seen: Dict[str, str] = {}
    for split, outfits in splits.items():
        for outfit in outfits:
            for item in outfit.items:
                prior = seen.get(item.item_id)
                if prior is not None and prior != split:
                    raise ValueError(
                        f"Data leakage: item '{item.item_id}' appears in both "
                        f"'{prior}' and '{split}'. Dataset splits must be disjoint."
                    )
                seen[item.item_id] = split


def generate_negative_samples(
    train_outfits: Sequence[Outfit], negatives_per_positive: int = 1
) -> List[Tuple[List[str], List[str]]]:
    """Create incompatible outfits by replacing items with same-category items
    from other outfits, and by cross-outfit mixing.

    Returns list of (negative_item_ids, source_positive_item_ids).
    """
    set_seed()
    pools: Dict[str, List[str]] = {c: [] for c in WEARABLE_CATEGORIES}
    for outfit in train_outfits:
        for item in outfit.items:
            if item.mapped_category in pools:
                pools[item.mapped_category].append(item.item_id)

    negatives: List[Tuple[List[str], List[str]]] = []
    for outfit in train_outfits:
        ids = [it.item_id for it in outfit.items]
        categories = [it.mapped_category for it in outfit.items]
        if not ids:
            continue
        for _ in range(negatives_per_positive):
            neg_ids = list(ids)
            if len(ids) >= 2 and random.random() < 0.7:
                # Replace one item with a different same-category item.
                pos = random.randrange(len(ids))
                cat = categories[pos]
                choices = [x for x in pools.get(cat, []) if x != ids[pos]]
                if choices:
                    neg_ids[pos] = random.choice(choices)
                else:
                    # Fall back to cross-outfit mixing.
                    other = random.choice(train_outfits)
                    neg_ids = [it.item_id for it in other.items][: len(ids)]
            else:
                other = random.choice(train_outfits)
                neg_ids = [it.item_id for it in other.items][: len(ids)]
            if neg_ids != ids:
                negatives.append((neg_ids, ids))
    return negatives


def write_jsonl(path: Path, records: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def prepare(dataset: PolyvoreDataset, output_dir: Path = OUTPUT_DIR) -> Dict[str, int]:
    """Run the full preprocessing pipeline and write JSONL artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = dataset.load_all_splits()
    check_no_leakage(splits)
    cleaned = {name: clean_outfits(items)[0] for name, items in splits.items()}

    train = cleaned["train"]
    valid = cleaned["valid"]
    negatives = generate_negative_samples(train)
    valid_negatives = generate_negative_samples(valid)

    item_categories = {
        item.item_id: item.mapped_category
        for items in cleaned.values()
        for outfit in items
        for item in outfit.items
    }
    available_ids = sorted({
        item.item_id
        for items in cleaned.values()
        for outfit in items
        for item in outfit.items
        if item.image_path
    })
    missing_ids = sorted(set(item_categories) - set(available_ids))
    (output_dir / "available_item_ids.json").write_text(
        json.dumps(available_ids, indent=2), encoding="utf-8"
    )
    (output_dir / "missing_item_ids.json").write_text(
        json.dumps(missing_ids, indent=2), encoding="utf-8"
    )

    def compat_record(label: int, item_ids: List[str]) -> dict:
        return {
            "label": label,
            "items": item_ids,
            "categories": {
                item_id: item_categories.get(item_id, "Other") for item_id in item_ids
            },
        }

    summary = {}
    summary["outfits_train"] = write_jsonl(
        output_dir / "outfits_train.jsonl",
        ({"set_id": o.set_id, "split": o.split,
          "items": [{"id": i.item_id, "category": i.mapped_category} for i in o.items]}
         for o in train),
    )
    summary["outfits_valid"] = write_jsonl(
        output_dir / "outfits_valid.jsonl",
        ({"set_id": o.set_id, "split": o.split,
          "items": [{"id": i.item_id, "category": i.mapped_category} for i in o.items]}
         for o in cleaned["valid"]),
    )
    summary["outfits_test"] = write_jsonl(
        output_dir / "outfits_test.jsonl",
        ({"set_id": o.set_id, "split": o.split,
          "items": [{"id": i.item_id, "category": i.mapped_category} for i in o.items]}
         for o in cleaned["test"]),
    )
    summary["compatibility_train"] = write_jsonl(
        output_dir / "compatibility_train.jsonl",
        (
            [compat_record(1, [i.item_id for i in o.items]) for o in train]
            + [compat_record(0, neg) for neg, _ in negatives]
        ),
    )
    summary["compatibility_val"] = write_jsonl(
        output_dir / "compatibility_val.jsonl",
        (
            [compat_record(1, [i.item_id for i in o.items]) for o in valid]
            + [compat_record(0, neg) for neg, _ in valid_negatives]
        ),
    )
    summary["item_distribution"] = item_distribution(train)
    summary["images_available"] = len(available_ids)
    summary["images_missing"] = len(missing_ids)
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess the Polyvore dataset")
    parser.add_argument("--root", default="datasets/polyvore", help="Dataset metadata root")
    parser.add_argument("--images", default=None, help="Image root (default: <root>/images)")
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    dataset = PolyvoreDataset(args.root, args.images)
    summary = prepare(dataset, Path(args.output))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
