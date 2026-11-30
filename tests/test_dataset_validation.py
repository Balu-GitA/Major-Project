# tests/test_dataset_validation.py
"""Tests for downloaded-name aliases and metadata validation."""

import json

from training.dataset import PolyvoreDataset
from training.validate_dataset import validate


def _write_fixture(root):
    outfits = []
    for set_id in ("1", "2", "3"):
        outfits.append({
            "set_id": set_id,
            "items": [
                {"index": i, "name": name, "categoryid": cid,
                 "image": f"http://example.invalid/img?tid={100 + i}"}
                for i, (name, cid) in enumerate([("blue jeans", 1), ("cotton t-shirt", 2)])
            ],
        })
    for split, outfit in zip(("train", "valid", "test"), outfits):
        (root / f"{split}_no_dup.json").write_text(json.dumps([outfit]), encoding="utf-8")
    (root / "category_id.txt").write_text("1 jeans\n2 t-shirt\n", encoding="utf-8")
    # Actual filenames shipped in polyvore.tar.gz (different from README names).
    (root / "fill_in_blank_test.json").write_text(
        json.dumps([{
            "question": ["1_0"],
            "answers": ["1_1", "9_0", "9_1", "9_2"],
            "blank_position": 2,  # 1-based position in the original outfit
        }]),
        encoding="utf-8",
    )
    (root / "fashion_compatibility_prediction.txt").write_text(
        "1 1_0 1_1\n0 1_0 9_1\n", encoding="utf-8"
    )


def test_loader_accepts_archive_filenames(tmp_path):
    _write_fixture(tmp_path)
    ds = PolyvoreDataset(tmp_path)
    fitb = ds.load_fitb()
    cp = ds.load_cp()
    assert len(fitb) == 1
    assert fitb[0].answers[0] == "1_1"
    assert len(cp) == 2
    assert [sample.label for sample in cp] == [1, 0]


def test_validator_metadata_only_fixture(tmp_path):
    _write_fixture(tmp_path)
    report = validate(tmp_path, None, strict=False)
    assert report["status"] == "METADATA_ONLY"
    assert report["metadata_files"]["fitb"] == "fill_in_blank_test.json"
    assert report["metadata_files"]["cp"] == "fashion_compatibility_prediction.txt"
    assert report["fitb"]["bad_blank_position"] == 0
    assert report["images"]["status"] == "SKIPPED_NO_IMAGE_ROOT"
    assert report["errors"] == []
