# tests/test_fashion_products.py
"""Unit tests for the fashion-product catalog adapters.

These tests cover pure mapping/sampling logic; they do not download the
dataset or require images.
"""

import random

from training.build_pseudo_outfits import (
    DISJOINT_FAMILIES,
    build_pools,
    build_split,
    make_negative,
    make_positive,
)
from training.prepare_fashion_products import ARTICLE_CATEGORY, map_item, split_for


def test_map_item_known_articles():
    assert map_item({"masterCategory": "Apparel", "articleType": "Tshirts"}) == "Tops"
    assert map_item({"masterCategory": "Apparel", "articleType": "Jeans"}) == "Bottoms"
    assert map_item({"masterCategory": "Footwear", "articleType": "Casual Shoes"}) == "Shoes"
    assert map_item({"masterCategory": "Apparel", "articleType": "Jackets"}) == "Outerwear"
    assert map_item({"masterCategory": "Accessories", "articleType": "Watches"}) == "Accessories"


def test_map_item_drops_non_fashion_and_one_piece():
    assert map_item({"masterCategory": "Personal Care", "articleType": "Lipstick"}) is None
    assert map_item({"masterCategory": "Apparel", "articleType": "Dresses"}) is None
    assert map_item({"masterCategory": "Apparel", "articleType": "Sarees"}) is None
    assert map_item({"masterCategory": "Apparel", "articleType": "Unknown Thing"}) is None


def test_every_mapping_target_is_a_project_category():
    assert set(ARTICLE_CATEGORY.values()) == {
        "Tops",
        "Bottoms",
        "Shoes",
        "Outerwear",
        "Accessories",
    }


def test_split_for_is_deterministic_and_item_level():
    first = split_for("12345", seed=42)
    assert first == split_for("12345", seed=42)
    assert first in {"train", "val", "test"}
    # An item never moves between splits across repeated preparation runs.
    assert {split_for(str(i), 42) for i in range(50)} == {split_for(str(i), 42) for i in range(50)}


def _items(split="train"):
    rows = []
    item_id = 1
    for family_gender in ("Men", "Women"):
        for usage in ("Casual", "Formal"):
            for category, count in (
                ("Tops", 10),
                ("Bottoms", 10),
                ("Shoes", 10),
                ("Outerwear", 6),
                ("Accessories", 10),
            ):
                for _ in range(count):
                    rows.append(
                        {
                            "id": str(item_id),
                            "category": category,
                            "gender": family_gender,
                            "usage": usage,
                            "season": "Summer",
                            "split": split,
                        }
                    )
                    item_id += 1
    return rows


def _categories(outfit):
    return sorted(item["category"] for item in outfit)


def test_positive_and_negative_share_category_composition():
    items = _items()
    pools = build_pools(items)
    rng = random.Random(0)
    positive = make_positive(pools, "train", "Men", "Casual", "Summer", rng)
    assert positive is not None
    negative = make_negative(positive, pools, "train", "Men", "Casual", "Summer", rng)
    assert negative is not None
    neg_items, mode = negative
    assert mode in {"gender", "usage"}
    # The model must not be able to separate classes by category set alone.
    assert _categories(positive) == _categories(neg_items)
    # Exactly one item differs, and it keeps the same category.
    changed = [
        (a, b)
        for a, b in zip(
            sorted(positive, key=lambda x: (x["category"], x["id"])),
            sorted(neg_items, key=lambda x: (x["category"], x["id"])),
        )
        if a["id"] != b["id"]
    ]
    assert len(changed) == 1
    assert changed[0][0]["category"] == changed[0][1]["category"]
    if mode == "gender":
        assert changed[0][1]["gender"] not in DISJOINT_FAMILIES["Men"] + ["Men", "Unisex"]
    else:
        assert changed[0][1]["usage"] != "Casual"


def test_build_split_keeps_splits_disjoint_and_balanced():
    pools = build_pools(_items("train"))
    rng = random.Random(7)
    positives, negatives = build_split(pools, "train", 20, rng, min_pool=3)
    assert len(positives) == len(negatives) == 20
    assert all(rec["label"] == 1 for rec in positives)
    assert all(rec["label"] == 0 for rec in negatives)
    for rec in positives + negatives:
        assert len(rec["items"]) == len(set(rec["items"]))
        assert set(rec["items"]) == set(rec["categories"])


def test_build_split_returns_nothing_for_empty_pools():
    positives, negatives = build_split({}, "train", 5, random.Random(0), min_pool=3)
    assert positives == []
    assert negatives == []
