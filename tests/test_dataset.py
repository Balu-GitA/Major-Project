# tests/test_dataset.py
"""Dataset/preprocessing tests using synthetic fixtures (Phase 1)."""

import json

from training.categories import map_category_name
from training.dataset import Outfit, OutfitItem, PolyvoreDataset
from training.preprocess import (
    check_no_leakage,
    clean_outfits,
    generate_negative_samples,
)


def test_category_mapping():
    assert map_category_name("Blue Jeans") == "Bottoms"
    assert map_category_name("Running sneakers") == "Shoes"
    assert map_category_name("Leather jacket") == "Outerwear"
    assert map_category_name("Cotton t-shirt") == "Tops"
    assert map_category_name("Handbag") == "Accessories"
    assert map_category_name("background") == "Skip"


def _outfit(set_id, specs):
    return Outfit(
        set_id=set_id,
        items=[
            OutfitItem(f"{set_id}_{i}", name, cid, cat)
            for i, (name, cid, cat) in enumerate(specs)
        ],
        split="train",
    )


def test_clean_outfits_drops_non_wearable():
    o = _outfit("1", [("Jeans", 1, "Bottoms"), ("Tee", 2, "Tops")])
    cleaned, removed = clean_outfits([o])
    assert len(cleaned) == 1
    assert len(cleaned[0].items) == 2
    assert removed == 0


def test_no_leakage_detection():
    item = OutfitItem("dup_0", "x", 1, "Tops")
    splits = {
        "train": [Outfit("a", [item], "train")],
        "test": [Outfit("b", [item], "test")],
    }
    try:
        check_no_leakage(splits)
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "leakage" in str(exc).lower()


def test_negative_samples_differ_from_positive():
    a = _outfit("a", [("Tee", 1, "Tops"), ("Jeans", 2, "Bottoms")])
    b = _outfit("b", [("Shirt", 1, "Tops"), ("Skirt", 2, "Bottoms")])
    negs = generate_negative_samples([a, b], negatives_per_positive=2)
    assert len(negs) == 4
    for neg_ids, pos_ids in negs:
        assert len(neg_ids) == 2
        assert neg_ids != pos_ids


def test_dataset_requires_downloaded_files(tmp_path):
    ds = PolyvoreDataset(tmp_path)
    try:
        ds.load_split("train")
        assert False, "expected FileNotFoundError"
    except FileNotFoundError:
        pass


def _write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_prepare_end_to_end_with_synthetic_fixture(tmp_path):
    """Verify the full preprocessing pipeline on a small synthetic Polyvore-like dataset."""
    outfits = []
    for s, split in enumerate(["train", "valid", "test"]):
        items = []
        for i, (name, cid) in enumerate([("Blue Jeans", 1), ("Cotton Tee", 2)]):
            items.append({
                "index": i, "name": name, "price": 10, "likes": 1,
                "image": f"{s}_{i}.jpg", "categoryid": cid,
            })
        outfits.append({"set_id": str(s), "items": items})
    _write_json(tmp_path / "train_no_dup.json", [outfits[0]])
    _write_json(tmp_path / "valid_no_dup.json", [outfits[1]])
    _write_json(tmp_path / "test_no_dup.json", [outfits[2]])
    (tmp_path / "category_id.txt").write_text("1 jeans\n2 t-shirt\n", encoding="utf-8")
    _write_json(tmp_path / "fill_in_the_blank_test.json", [{
        "question": ["0_0", "0_1"], "answers": ["0_0", "9_0", "9_1", "9_2"],
        "blank_position": 0,
    }])
    (tmp_path / "fashion-compatibility-prediction.txt").write_text(
        "1 0_0 0_1\n0 0_0 9_1\n", encoding="utf-8"
    )

    from training.preprocess import prepare

    output = tmp_path / "processed"
    summary = prepare(PolyvoreDataset(tmp_path), output)
    assert summary["outfits_train"] == 1
    assert summary["outfits_valid"] == 1
    assert summary["outfits_test"] == 1
    assert summary["compatibility_train"] >= 1
    assert summary["compatibility_val"] >= 1
    assert (output / "outfits_train.jsonl").exists()
    assert (output / "compatibility_val.jsonl").exists()

    first = json.loads((output / "compatibility_train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert "categories" in first
    assert set(first["categories"].values()) <= {"Tops", "Bottoms", "Other", "Skip"}
