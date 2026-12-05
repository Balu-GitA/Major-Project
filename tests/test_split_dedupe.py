# tests/test_split_dedupe.py
"""Split assignment must key on image content, not item id.

The catalog contains byte-identical products under different ids. Id-based
hashing leaked 64 test images into training; these tests lock in the fix.
"""

from training.prepare_fashion_products import split_for
from training.regroup_splits_by_image import split_for_hash, spanning_groups


def test_split_uses_content_key_not_id():
    # Two ids with identical image content always get the same split.
    a = split_for("1001", 42, content_key="same-md5")
    b = split_for("9999", 42, content_key="same-md5")
    assert a == b
    assert a in {"train", "val", "test"}


def test_split_is_deterministic():
    assert split_for("1001", 42, content_key="abc") == split_for("1001", 42, content_key="abc")
    assert split_for_hash("abc", 42) == split_for_hash("abc", 42)


def test_split_ratio_is_roughly_80_10_10():
    buckets = {"train": 0, "val": 0, "test": 0}
    for i in range(5000):
        buckets[split_for_hash(f"hash-{i}", 42)] += 1
    assert 0.77 < buckets["train"] / 5000 < 0.83
    assert 0.07 < buckets["val"] / 5000 < 0.13
    assert 0.07 < buckets["test"] / 5000 < 0.13


def test_spanning_groups_detects_and_clears_leakage():
    rows = [
        {"id": "1", "image_md5": "dup", "split": "train"},
        {"id": "2", "image_md5": "dup", "split": "test"},
        {"id": "3", "image_md5": "unique", "split": "val"},
    ]
    before = spanning_groups(rows)
    assert before["groups_spanning_splits"] == 1
    assert before["items_in_spanning_groups"] == 2

    for row in rows:
        row["split"] = split_for_hash(row["image_md5"], 42)
    after = spanning_groups(rows)
    assert after["groups_spanning_splits"] == 0
    assert after["items_in_spanning_groups"] == 0
