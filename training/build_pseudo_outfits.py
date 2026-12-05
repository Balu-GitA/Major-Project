# training/build_pseudo_outfits.py
"""Build weakly supervised pseudo-outfits from catalog metadata.

IMPORTANT: The fashion product catalog has **no human-curated outfits** and no
FITB/compatibility labels. This script composes outfits from real catalog items
using explicit, documented rules:

* same gender family (Unisex may join Men/Women/Boys/Girls),
* same ``usage`` (Casual/Formal/Ethnic/Sports/...),
* a valid category composition (Tops + Bottoms + Shoes, optional Outerwear and
  Accessories),
* season preference when available.

Negatives keep the same category composition but replace one item with a
same-category item from a **different gender family** or a **different usage**.
Because category composition is identical for positive and negative outfits,
the model cannot succeed by learning category co-occurrence alone.

These labels are heuristic, not ground truth. Any metric computed from them is
a weak-supervision metric and must be labelled as such. The Polyvore FITB /
CP-AUC benchmarks remain unavailable for this catalog.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CATEGORIES = ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"]
GENDER_FAMILIES: Dict[str, set] = {
    "Men": {"Men", "Unisex"},
    "Women": {"Women", "Unisex"},
    "Boys": {"Boys", "Unisex"},
    "Girls": {"Girls", "Unisex"},
}
# Families that are disjoint, for convincing gender-mismatch negatives.
DISJOINT_FAMILIES = {
    "Men": ["Women", "Girls", "Boys"],
    "Women": ["Men", "Boys", "Girls"],
    "Boys": ["Men", "Women", "Girls"],
    "Girls": ["Men", "Women", "Boys"],
}


def load_items(path: Path) -> List[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


def build_pools(items: List[dict]) -> Dict[Tuple[str, str, str, str], List[dict]]:
    pools: Dict[Tuple[str, str, str, str], List[dict]] = defaultdict(list)
    for item in items:
        for family, allowed in GENDER_FAMILIES.items():
            if item["gender"] in allowed:
                pools[(item["split"], family, item["usage"], item["category"])].append(item)
    return pools


def sample_item(
    pool: List[dict],
    rng: random.Random,
    season: Optional[str],
    exclude: set,
) -> Optional[dict]:
    if season:
        seasonal = [it for it in pool if it["season"] == season and it["id"] not in exclude]
        if len(seasonal) >= 3:
            return rng.choice(seasonal)
    choices = [it for it in pool if it["id"] not in exclude]
    return rng.choice(choices) if choices else None


def choose_context(
    pools: Dict[Tuple[str, str, str, str], List[dict]],
    split: str,
    rng: random.Random,
    min_pool: int,
) -> Optional[Tuple[str, str, str]]:
    """Pick a gender family / usage / season with enough items."""
    contexts = []
    seen = set()
    for (p_split, family, usage, category), pool in pools.items():
        if p_split != split or category not in {"Tops", "Bottoms", "Shoes"}:
            continue
        if len(pool) < min_pool:
            continue
        for season in {None, pool[0]["season"]}:
            key = (family, usage, season)
            if key not in seen:
                seen.add(key)
                contexts.append(key)
    if not contexts:
        return None
    return rng.choice(contexts)


def make_positive(
    pools: Dict[Tuple[str, str, str, str], List[dict]],
    split: str,
    family: str,
    usage: str,
    season: Optional[str],
    rng: random.Random,
) -> Optional[List[dict]]:
    chosen: List[dict] = []
    used: set = set()
    composition = ["Tops", "Bottoms", "Shoes"]
    if rng.random() < 0.35:
        composition.append("Outerwear")
    if rng.random() < 0.60:
        composition.append("Accessories")
    for category in composition:
        item = sample_item(pools.get((split, family, usage, category), []), rng, season, used)
        if item is None:
            return None
        chosen.append(item)
        used.add(item["id"])
    rng.shuffle(chosen)
    return chosen


def make_negative(
    positive: List[dict],
    pools: Dict[Tuple[str, str, str, str], List[dict]],
    split: str,
    family: str,
    usage: str,
    season: Optional[str],
    rng: random.Random,
) -> Optional[Tuple[List[dict], str]]:
    """Replace one item with a same-category item from a different context."""
    candidates = [i for i in positive if i["category"] in {"Tops", "Bottoms", "Shoes", "Outerwear"}]
    if not candidates:
        candidates = positive
    rng.shuffle(candidates)
    for target in candidates:
        category = target["category"]
        mode = "gender" if rng.random() < 0.5 else "usage"
        replacement = None
        if mode == "gender":
            families = list(DISJOINT_FAMILIES.get(family, []))
            rng.shuffle(families)
            for other_family in families:
                pool = pools.get((split, other_family, usage, category), [])
                others = [it for it in pool if it["id"] != target["id"]]
                if others:
                    replacement = rng.choice(others)
                    break
        if replacement is None:
            mode = "usage"
            usages = [u for u in {k[2] for k in pools if k[0] == split and k[1] == family and k[3] == category} if u != usage]
            rng.shuffle(usages)
            for other_usage in usages:
                pool = pools.get((split, family, other_usage, category), [])
                others = [it for it in pool if it["id"] != target["id"]]
                if others:
                    replacement = rng.choice(others)
                    break
        if replacement is None:
            continue
        negative = [replacement if it["id"] == target["id"] else it for it in positive]
        if [it["id"] for it in negative] != [it["id"] for it in positive]:
            return negative, mode
    return None


def record(outfit: List[dict], label: int, split: str, index: int, rule: str, context: dict) -> dict:
    return {
        "set_id": f"{split}-{index:06d}",
        "split": split,
        "label": label,
        "items": [it["id"] for it in outfit],
        "categories": {it["id"]: it["category"] for it in outfit},
        "gender": context.get("gender"),
        "usage": context.get("usage"),
        "season": context.get("season"),
        "source": "weak-pseudo-outfit",
        "rule": rule,
    }


def build_split(
    pools: Dict[Tuple[str, str, str, str], List[dict]],
    split: str,
    count: int,
    rng: random.Random,
    min_pool: int,
    attempts_factor: int = 20,
) -> Tuple[List[dict], List[dict]]:
    positives: List[dict] = []
    negatives: List[dict] = []
    seen = set()
    attempts = 0
    while len(positives) < count and attempts < count * attempts_factor:
        attempts += 1
        context = choose_context(pools, split, rng, min_pool)
        if context is None:
            break
        family, usage, season = context
        positive = make_positive(pools, split, family, usage, season, rng)
        if positive is None:
            continue
        key = frozenset(it["id"] for it in positive)
        if key in seen:
            continue
        seen.add(key)
        ctx = {"gender": family, "usage": usage, "season": season}
        positives.append(record(positive, 1, split, len(positives), "same-family-usage-composition", ctx))
        negative = make_negative(positive, pools, split, family, usage, season, rng)
        if negative is not None:
            neg_items, mode = negative
            negatives.append(record(neg_items, 0, split, len(negatives), f"{mode}-mismatch", ctx))
    return positives, negatives


def write_jsonl(path: Path, records: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build weakly supervised pseudo-outfits")
    parser.add_argument("--items", default="datasets/fashion_product/items.jsonl")
    parser.add_argument("--output", default="datasets/processed")
    parser.add_argument("--train", type=int, default=12000)
    parser.add_argument("--val", type=int, default=1500)
    parser.add_argument("--test", type=int, default=1500)
    parser.add_argument("--min-pool", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    items = load_items(Path(args.items))
    pools = build_pools(items)
    output = Path(args.output)

    summary = {
        "source": "weak-pseudo-outfits-from-catalog-metadata",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "note": "Heuristic labels, NOT human-curated outfits and NOT a FITB/CP benchmark.",
        "seed": args.seed,
        "min_pool": args.min_pool,
        "splits": {},
    }

    for split, count in (("train", args.train), ("val", args.val), ("test", args.test)):
        positives, negatives = build_split(pools, split, count, rng, args.min_pool)
        combined = positives + negatives
        rng.shuffle(combined)
        write_jsonl(output / f"compatibility_{split}.jsonl", combined)
        write_jsonl(output / f"outfits_{split}.jsonl", positives)
        summary["splits"][split] = {
            "positives": len(positives),
            "negatives": len(negatives),
            "avg_items": round(
                sum(len(r["items"]) for r in positives) / len(positives), 2
            ) if positives else 0,
            "negative_rules": dict(Counter(r["rule"] for r in negatives)),
        }

    (output / "pseudo_outfit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
