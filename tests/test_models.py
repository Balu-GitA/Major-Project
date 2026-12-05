# tests/test_models.py
"""Model unit tests (stubs assert placeholder behavior until Phases 4-6)."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import datasets

from backend.models.categorizer import Categorizer
from backend.models.embedder import Embedder
from backend.models.compatibility import CATEGORY_TO_IDX, CompatibilityModel, OutfitCompatibilityModel
from training.train_categorizer import CATEGORIES, canonicalize_classes


def test_categorizer_placeholder():
    c = Categorizer()
    assert c.is_loaded() is False
    cat, conf = c.predict("nonexistent.jpg")
    assert cat is None and conf is None


def test_embedder_placeholder():
    e = Embedder()
    assert e.is_loaded() is False
    assert e.embed("nonexistent.jpg") is None


def test_compatibility_placeholder():
    m = CompatibilityModel()
    assert m.is_loaded() is False
    assert m.score_outfit([]) is None


def test_canonicalize_classes_matches_deployment_order(tmp_path: Path):
    # ImageFolder sorts class folders alphabetically, which would put
    # Accessories first. Training targets must be remapped to CATEGORIES order
    # or the API decodes every logit with the wrong label.
    for name in sorted(CATEGORIES):
        folder = tmp_path / name
        folder.mkdir()
        Image.new("RGB", (8, 8), (32, 32, 32)).save(folder / "sample.jpg")

    dataset = datasets.ImageFolder(str(tmp_path))
    assert dataset.classes != CATEGORIES  # alphabetical by default
    before = dict(dataset.samples)
    canonicalize_classes(dataset)

    assert dataset.classes == CATEGORIES
    assert dataset.class_to_idx == {name: i for i, name in enumerate(CATEGORIES)}
    assert dataset.targets == [target for _, target in dataset.samples]
    for path, target in dataset.samples:
        assert Path(path).parent.name == CATEGORIES[target]
    assert before != dict(dataset.samples)  # remap actually changed indices


def test_checkpoint_categories_follows_class_to_idx():
    # A checkpoint trained before the remap stored logits in alphabetical order.
    alphabetical = sorted(CATEGORIES)
    payload = {
        "categories": list(CATEGORIES),
        "class_to_idx": {name: i for i, name in enumerate(alphabetical)},
    }
    assert Categorizer._checkpoint_categories(payload) == alphabetical


def test_checkpoint_categories_falls_back_to_categories_list():
    assert Categorizer._checkpoint_categories({"categories": list(CATEGORIES)}) == CATEGORIES


def test_checkpoint_categories_rejects_invalid_payloads():
    assert Categorizer._checkpoint_categories({}) is None
    assert Categorizer._checkpoint_categories({"categories": ["Tops", "Shoes"]}) is None
    assert (
        Categorizer._checkpoint_categories(
            {"class_to_idx": {"Tops": 0, "Bottoms": 0, "Shoes": 2, "Outerwear": 3, "Accessories": 4}}
        )
        is None
    )


def _compat_batch(bsz: int = 2, length: int = 4):
    generator = torch.Generator().manual_seed(0)
    emb = torch.randn(bsz, length, 512, generator=generator)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    cats = torch.zeros(bsz, length, dtype=torch.long)
    for i, name in enumerate(("Tops", "Bottoms", "Shoes", "Accessories", "Outerwear")):
        if i < length:
            cats[:, i] = CATEGORY_TO_IDX[name]
    mask = torch.zeros(bsz, length, dtype=torch.bool)
    return emb, cats, mask


def test_compatibility_forward_all_pooling_modes():
    for pooling in ("cross", "mean_std", "mean_std_gated_cross"):
        model = OutfitCompatibilityModel(pooling=pooling)
        with torch.no_grad():
            scores = model(*_compat_batch())
        assert scores.shape == (2,)
        assert torch.all(scores >= 0) and torch.all(scores <= 1)


def test_compatibility_padding_does_not_change_scores():
    # Padding tokens must be masked out; otherwise variable-length outfits score
    # differently depending on batch composition. Compare the same 3 real items
    # passed as [3 items] vs [3 items + 2 masked junk tokens].
    model = OutfitCompatibilityModel(pooling="mean_std_gated_cross")
    model.eval()
    emb, cats, _ = _compat_batch(length=5)
    junk_emb = torch.randn(2, 2, 512, generator=torch.Generator().manual_seed(1))
    junk_cats = torch.full((2, 2), CATEGORY_TO_IDX["Other"], dtype=torch.long)

    short_emb, short_cats = emb[:, :3], cats[:, :3]
    long_emb = torch.cat([emb[:, :3], junk_emb], dim=1)
    long_cats = torch.cat([cats[:, :3], junk_cats], dim=1)
    long_mask = torch.zeros(2, 5, dtype=torch.bool)
    long_mask[:, 3:] = True
    with torch.no_grad():
        a = model(short_emb, short_cats, None)
        b = model(long_emb, long_cats, long_mask)
    assert torch.allclose(a, b, atol=1e-5)


def test_compatibility_checkpoint_roundtrip(tmp_path: Path):
    model = OutfitCompatibilityModel(pooling="mean_std_gated_cross", category_scale=0.1)
    path = tmp_path / "compat.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "input_dim": 512,
                "d_model": 256,
                "nhead": 8,
                "num_layers": 2,
                "dim_feedforward": 512,
                "dropout": 0.1,
                "pooling": "mean_std_gated_cross",
                "category_scale": 0.1,
                "category_init_std": 0.02,
                "gate_init": 0.0,
            },
        },
        path,
    )
    wrapper = CompatibilityModel(checkpoint_path=path, device="cpu")
    wrapper.load()
    assert wrapper.is_loaded(), wrapper.load_error
    emb, _, _ = _compat_batch(length=3)
    score = wrapper.score_outfit(emb[0].numpy(), ["Tops", "Bottoms", "Shoes"])
    assert score is not None and 0.0 <= score <= 1.0
