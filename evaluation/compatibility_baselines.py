#!/usr/bin/env python
"""Compatibility diagnostics, baselines and controlled experiments.

This script implements Task 2 (systematic investigation), Task 3 (baselines)
and Task 5 (small controlled experiments) for the Transformer compatibility
model. Everything is evaluated on the same held-out pseudo-outfit split unless
explicitly marked otherwise. All label sources are heuristic; results are
weak-supervision numbers, never Polyvore FITB/CP-AUC.

Usage (GPU venv recommended):
    .\\.venv-gpu\\Scripts\\python.exe evaluation\\compatibility_baselines.py `
        --output evaluation\\results\\compatibility_baselines.json
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.models.compatibility import (  # noqa: E402
    CATEGORY_TO_IDX,
    OutfitCompatibilityModel,
)

EMBED_DIM = 512
MAX_ITEMS = 8
CATEGORY_IDS = {name: idx for name, idx in CATEGORY_TO_IDX.items()}


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_embeddings(path: Path) -> Dict[str, np.ndarray]:
    embeddings: Dict[str, np.ndarray] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        vec = np.frombuffer(base64.b64decode(rec["embedding_b64"]), dtype=np.float32)
        embeddings[str(rec["id"])] = np.array(vec, dtype=np.float32, copy=True)
    return embeddings


def load_items(path: Path) -> Dict[str, dict]:
    return {str(row["id"]): row for row in load_jsonl(path)}


def category_of(record: dict, item_id: str, items: Dict[str, dict]) -> str:
    cats = record.get("categories") or {}
    return cats.get(item_id) or items.get(item_id, {}).get("category", "Other")


class OutfitDataset(Dataset):
    def __init__(
        self,
        records: Sequence[dict],
        embeddings: Dict[str, np.ndarray],
        items: Dict[str, dict],
        limit: int = 0,
        seed: int = 0,
        min_items: int = 2,
        max_items: int = MAX_ITEMS,
    ):
        usable = []
        for rec in records:
            ids = [str(i) for i in rec.get("items", [])]
            if not (min_items <= len(ids) <= max_items):
                continue
            if any(i not in embeddings for i in ids):
                continue
            usable.append(rec)
        if limit and len(usable) > limit:
            rng = random.Random(seed)
            usable = rng.sample(usable, limit)

        self.records = usable
        self.examples = []
        for rec in usable:
            ids = [str(i) for i in rec["items"]]
            self.examples.append(
                {
                    "emb": np.stack([embeddings[i] for i in ids]).astype(np.float32),
                    "cat": np.array(
                        [CATEGORY_IDS.get(category_of(rec, i, items), CATEGORY_IDS["Other"]) for i in ids],
                        dtype=np.int64,
                    ),
                    "label": float(rec["label"]),
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        return self.examples[idx]


def collate(batch: List[dict]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(example["emb"]) for example in batch)
    size = len(batch)
    emb = np.zeros((size, max_len, EMBED_DIM), dtype=np.float32)
    cats = np.full((size, max_len), CATEGORY_IDS["Other"], dtype=np.int64)
    mask = np.ones((size, max_len), dtype=bool)  # True = padding
    labels = np.zeros(size, dtype=np.float32)
    for row, example in enumerate(batch):
        length = len(example["emb"])
        emb[row, :length] = example["emb"]
        cats[row, :length] = example["cat"]
        mask[row, :length] = False
        labels[row] = example["label"]
    return (
        torch.from_numpy(emb),
        torch.from_numpy(cats),
        torch.from_numpy(mask),
        torch.from_numpy(labels),
    )


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict:
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(labels, scores)) if len(set(labels)) > 1 else None,
        "accuracy": float((pred == labels).mean()),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": threshold,
    }


def distribution(scores: np.ndarray) -> dict:
    scores = np.asarray(scores, dtype=np.float64)
    return {
        "count": int(len(scores)),
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "min": float(scores.min()),
        "max": float(scores.max()),
        "p10": float(np.percentile(scores, 10)),
        "p50": float(np.percentile(scores, 50)),
        "p90": float(np.percentile(scores, 90)),
    }


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    for emb, cats, mask, y in loader:
        pred = model(emb.to(device), cats.to(device), mask.to(device))
        scores.append(pred.detach().float().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(scores)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class MeanMLP(nn.Module):
    """MLP compatibility classifier on the masked mean of CLIP embeddings."""

    def __init__(self, input_dim: int = EMBED_DIM, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, emb: torch.Tensor, cats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = (~mask).float().unsqueeze(-1)
        pooled = (emb * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return torch.sigmoid(self.head(pooled).squeeze(-1))


class TransformerNoCross(nn.Module):
    """Transformer encoder with masked mean pooling (no cross-attention)."""

    def __init__(
        self,
        input_dim: int = EMBED_DIM,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.category_emb = nn.Embedding(len(CATEGORY_IDS), d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, emb: torch.Tensor, cats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(emb) + self.category_emb(cats)
        x = self.encoder(x, src_key_padding_mask=mask)
        valid = (~mask).float().unsqueeze(-1)
        pooled = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return torch.sigmoid(self.head(self.norm(pooled)).squeeze(-1))


def build_cross_model(pooling: str = "cross") -> OutfitCompatibilityModel:
    """Legacy ``cross`` pooling or the improved ``mean_std_gated_cross`` variant."""
    return OutfitCompatibilityModel(
        pooling=pooling,
        category_scale=1.0 if pooling == "cross" else 0.1,
        category_init_std=1.0 if pooling == "cross" else 0.02,
    )


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 12,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    patience: int = 3,
    use_amp: bool = False,
) -> Tuple[List[dict], np.ndarray, np.ndarray]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCELoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history: List[dict] = []
    best_auc = -1.0
    best_state: Optional[dict] = None
    best_val = (np.array([]), np.array([]))
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for emb, cats, mask, y in train_loader:
            emb = emb.to(device, non_blocking=True)
            cats = cats.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                pred = model(emb, cats, mask)
            # BCE is unsafe under autocast; compute it in fp32 outside the region.
            loss = criterion(pred.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * len(y)
            seen += len(y)

        val_y, val_scores = predict(model, val_loader, device)
        val_auc = roc_auc_score(val_y, val_scores) if len(set(val_y)) > 1 else 0.5
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(seen, 1),
                "val_auc": float(val_auc),
                "val_accuracy": float(((val_scores >= 0.5) == val_y).mean()),
            }
        )
        if val_auc > best_auc:
            best_auc = float(val_auc)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val = (val_y, val_scores)
            stale = 0
        else:
            stale += 1
            if patience and stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_val[0], best_val[1]


def overfit_experiment(
    train_dataset: OutfitDataset,
    val_dataset: OutfitDataset,
    device: torch.device,
    sample_size: int = 128,
    steps: int = 300,
    seed: int = 0,
) -> dict:
    """Can the models memorize a tiny real subset? Tests capacity, not quality."""
    rng = random.Random(seed)
    positives = [ex for ex in train_dataset.examples if ex["label"] == 1]
    negatives = [ex for ex in train_dataset.examples if ex["label"] == 0]
    subset = rng.sample(positives, sample_size // 2) + rng.sample(negatives, sample_size // 2)
    rng.shuffle(subset)

    class Tiny(Dataset):
        def __len__(self):
            return len(subset)

        def __getitem__(self, idx):
            return subset[idx]

    tiny_loader = make_loader(Tiny(), batch_size=32, shuffle=True)
    val_loader = make_loader(val_dataset, batch_size=128, shuffle=False)
    results = {}
    for name, model in (
        ("mlp", MeanMLP()),
        ("transformer_no_cross", TransformerNoCross()),
        ("transformer_cross", build_cross_model("cross")),
        ("transformer_cross_improved", build_cross_model("mean_std_gated_cross")),
    ):
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        criterion = nn.BCELoss()
        for _ in range(steps):
            for emb, cats, mask, y in tiny_loader:
                emb, cats, mask, y = emb.to(device), cats.to(device), mask.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(emb, cats, mask), y)
                loss.backward()
                optimizer.step()
        train_y, train_scores = predict(model, tiny_loader, device)
        val_y, val_scores = predict(model, val_loader, device)
        results[name] = {
            "train_auc": float(roc_auc_score(train_y, train_scores)),
            "train_accuracy": float(((train_scores >= 0.5) == train_y).mean()),
            "heldout_val_auc": float(roc_auc_score(val_y, val_scores)),
            "heldout_val_accuracy": float(((val_scores >= 0.5) == val_y).mean()),
        }
    return {"sample_size": sample_size, "steps": steps, "models": results}


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
NEUTRAL_COLORS = {
    "Black",
    "White",
    "Grey",
    "Silver",
    "Gold",
    "Beige",
    "Cream",
    "Off White",
    "Brown",
    "Taupe",
    "Metallic",
}
COLOR_FAMILY = {
    "Red": "warm",
    "Maroon": "warm",
    "Orange": "warm",
    "Yellow": "warm",
    "Pink": "warm",
    "Peach": "warm",
    "Rust": "warm",
    "Blue": "cool",
    "Navy Blue": "cool",
    "Green": "cool",
    "Teal": "cool",
    "Turquoise": "cool",
    "Purple": "cool",
    "Lavender": "cool",
    "Olive": "earth",
    "Khaki": "earth",
}
CLASHING_FAMILIES = {frozenset(("warm", "cool")): 0.25}


def color_harmony(first: str, second: str) -> float:
    a = first or ""
    b = second or ""
    if a == b:
        return 1.0
    if a in NEUTRAL_COLORS or b in NEUTRAL_COLORS:
        return 0.9
    fa, fb = COLOR_FAMILY.get(a), COLOR_FAMILY.get(b)
    if fa is None or fb is None:
        return 0.6
    if fa == fb:
        return 0.8
    return CLASHING_FAMILIES.get(frozenset((fa, fb)), 0.5)


def rule_score(record: dict, items: Dict[str, dict]) -> float:
    """Metadata color-harmony + composition rule (no gender/usage oracle)."""
    ids = [str(i) for i in record["items"]]
    colors = [items.get(i, {}).get("color", "") for i in ids]
    pair_scores = [
        color_harmony(colors[i], colors[j])
        for i in range(len(colors))
        for j in range(i + 1, len(colors))
    ]
    color_score = float(np.mean(pair_scores)) if pair_scores else 0.5
    present = {category_of(record, i, items) for i in ids}
    composition = 1.0 if {"Tops", "Bottoms", "Shoes"} <= present else 0.5
    if "Outerwear" in present or "Accessories" in present:
        composition = min(1.0, composition + 0.1)
    return float(0.75 * color_score + 0.25 * composition)


def clip_cosine(example: dict) -> float:
    emb = example["emb"]
    if len(emb) < 2:
        return 0.5
    sims = []
    for i in range(len(emb)):
        for j in range(i + 1, len(emb)):
            sims.append(float(emb[i] @ emb[j]))
    # Cosine similarities of CLIP fashion images are high (~0.6-0.8); map the
    # mean to [0, 1] monotonically. AUC is invariant to this mapping.
    return float(np.mean(sims))


def outfit_feature_vector(example: dict) -> np.ndarray:
    emb = example["emb"]
    mean = emb.mean(axis=0)
    std = emb.std(axis=0)
    sims = [float(emb[i] @ emb[j]) for i in range(len(emb)) for j in range(i + 1, len(emb))]
    if not sims:
        sims = [0.0]
    stats = np.array(
        [np.mean(sims), np.min(sims), np.max(sims), np.std(sims), float(len(emb))],
        dtype=np.float32,
    )
    return np.concatenate([mean, std, stats]).astype(np.float32)


def run_baselines(train_ds: OutfitDataset, test_ds: OutfitDataset, items: Dict[str, dict]) -> dict:
    test_y = np.array([ex["label"] for ex in test_ds.examples])
    results = {}

    rng = np.random.default_rng(0)
    results["random"] = binary_metrics(test_y, rng.random(len(test_y)))

    results["clip_cosine"] = binary_metrics(
        test_y, np.array([clip_cosine(ex) for ex in test_ds.examples])
    )

    results["rule_color_composition"] = binary_metrics(
        test_y, np.array([rule_score(rec, items) for rec in test_ds.records])
    )

    train_y = np.array([ex["label"] for ex in train_ds.examples])
    train_features = np.stack([outfit_feature_vector(ex) for ex in train_ds.examples])
    test_features = np.stack([outfit_feature_vector(ex) for ex in test_ds.examples])
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_features)
    test_scaled = scaler.transform(test_features)
    for c_value in (0.01, 0.1, 1.0):
        clf = LogisticRegression(C=c_value, max_iter=2000, solver="lbfgs", random_state=0)
        clf.fit(train_scaled, train_y)
        scores = clf.predict_proba(test_scaled)[:, 1]
        results[f"logreg_C{c_value}"] = binary_metrics(test_y, scores)

    return results


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def item_sets(records: Sequence[dict]) -> set:
    return {str(i) for rec in records for i in rec.get("items", [])}


def pairing_diagnostics(records: Sequence[dict], items: Dict[str, dict]) -> dict:
    positives = [r for r in records if int(r["label"]) == 1]
    negatives = [r for r in records if int(r["label"]) == 0]
    by_index = {}
    for rec in positives:
        by_index[rec["set_id"]] = rec
    checked = 0
    one_diff = 0
    same_category = 0
    replacement_usage = Counter()
    replacement_gender = Counter()
    for neg in negatives:
        pos = by_index.get(neg["set_id"])
        if not pos:
            continue
        checked += 1
        pos_ids = set(map(str, pos["items"]))
        neg_ids = set(map(str, neg["items"]))
        added = neg_ids - pos_ids
        removed = pos_ids - neg_ids
        if len(added) == 1 and len(removed) == 1:
            one_diff += 1
            added_id, removed_id = next(iter(added)), next(iter(removed))
            if category_of(neg, added_id, items) == category_of(pos, removed_id, items):
                same_category += 1
            replacement_usage[items.get(added_id, {}).get("usage")] += 1
            replacement_gender[items.get(added_id, {}).get("gender")] += 1
    return {
        "paired_records": checked,
        "exactly_one_item_replaced": one_diff,
        "replacement_keeps_category": same_category,
        "replacement_usage": dict(replacement_usage.most_common(8)),
        "replacement_gender": dict(replacement_gender.most_common(8)),
        "context_rule": dict(Counter(r.get("rule") for r in negatives)),
    }


def mask_invariance(model: nn.Module, device: torch.device) -> dict:
    """Padding must not change an outfit score (key_padding_mask check).

    Compares the *same* three real items passed as a length-3 sequence versus
    the same three items padded to length 5 with masked junk tokens. Comparing
    a 3-item outfit against a different 5-item outfit would measure item
    composition, not padding invariance.
    """
    generator = torch.Generator().manual_seed(0)
    emb = torch.randn(2, 3, EMBED_DIM, generator=generator)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    cats = torch.zeros(2, 3, dtype=torch.long)
    cats[:, 0] = CATEGORY_IDS["Tops"]
    cats[:, 1] = CATEGORY_IDS["Bottoms"]
    cats[:, 2] = CATEGORY_IDS["Shoes"]

    junk_emb = torch.randn(2, 2, EMBED_DIM, generator=generator)
    junk_cats = torch.full((2, 2), CATEGORY_IDS["Other"], dtype=torch.long)
    padded = torch.cat([emb, junk_emb], dim=1)
    padded_cats = torch.cat([cats, junk_cats], dim=1)
    mask_padded = torch.zeros(2, 5, dtype=torch.bool)
    mask_padded[:, 3:] = True

    attributes = [p for p in model.parameters() if p.requires_grad]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        short_scores = model(emb.to(device), cats.to(device), None)
        long_scores = model(padded.to(device), padded_cats.to(device), mask_padded.to(device))
    if was_training:
        model.train()
    return {
        "max_abs_difference": float((short_scores - long_scores).abs().max().item()),
        "trainable_parameters": int(sum(p.numel() for p in attributes)),
    }


def checkpoint_history(path: Path) -> dict:
    if not path.exists():
        return {"available": False, "path": str(path)}
    payload = torch.load(path, map_location="cpu")
    return {
        "available": True,
        "path": str(path),
        "epoch": payload.get("epoch"),
        "best_val_loss": payload.get("best_val_loss", payload.get("best_acc")),
        "history": payload.get("history", []),
        "config": payload.get("config", {}),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="datasets/processed")
    parser.add_argument("--items", default="datasets/fashion_product/items.jsonl")
    parser.add_argument("--checkpoint", default="backend/checkpoints/compatibility.pt")
    parser.add_argument("--output", default="evaluation/results/compatibility_baselines.json")
    parser.add_argument("--train-limit", type=int, default=8000)
    parser.add_argument("--val-limit", type=int, default=1000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-overfit", action="store_true")
    parser.add_argument("--skip-trained", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    processed = Path(args.processed)
    items = load_items(Path(args.items))
    embeddings = load_embeddings(processed / "embeddings.jsonl")
    train_records = load_jsonl(processed / "compatibility_train.jsonl")
    val_records = load_jsonl(processed / "compatibility_val.jsonl")
    test_records = load_jsonl(processed / "compatibility_test.jsonl")

    full_test = OutfitDataset(test_records, embeddings, items, min_items=2, max_items=MAX_ITEMS)
    full_train = OutfitDataset(train_records, embeddings, items, min_items=2, max_items=MAX_ITEMS)
    full_val = OutfitDataset(val_records, embeddings, items, min_items=2, max_items=MAX_ITEMS)
    train_subset = OutfitDataset(
        train_records, embeddings, items, limit=args.train_limit, seed=args.seed
    )
    val_subset = OutfitDataset(
        val_records, embeddings, items, limit=args.val_limit, seed=args.seed + 1
    )

    report: Dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "label_source": "catalog pseudo-outfits (heuristic; NOT Polyvore FITB/CP)",
        "splits": {
            "train": {"records": len(train_records), "usable": len(full_train)},
            "val": {"records": len(val_records), "usable": len(full_val)},
            "test": {"records": len(test_records), "usable": len(full_test)},
        },
        "diagnostics": {},
        "baselines": {},
        "trained_models": {},
        "overfit": {},
    }

    train_items = item_sets(train_records)
    val_items = item_sets(val_records)
    test_items = item_sets(test_records)
    label_counts = {
        split: dict(Counter(int(r["label"]) for r in records))
        for split, records in (("train", train_records), ("val", val_records), ("test", test_records))
    }
    score_samples = list(embeddings.values())[:5000]
    norms = np.array([float(np.linalg.norm(v)) for v in score_samples])
    test_y = np.array([ex["label"] for ex in full_test.examples])
    test_rule_scores = np.array([rule_score(r, items) for r in full_test.records])
    test_clip_scores = np.array([clip_cosine(ex) for ex in full_test.examples])

    report["diagnostics"] = {
        "label_counts": label_counts,
        "item_overlap": {
            "train_val": len(train_items & val_items),
            "train_test": len(train_items & test_items),
            "val_test": len(val_items & test_items),
        },
        "paired_set_ids": {
            split: {
                "records": len(records),
                "unique_set_ids": len({r["set_id"] for r in records}),
                "note": "each set_id has one positive and one matched negative",
                "sets_with_exactly_two_records": sum(
                    1
                    for sid in {r["set_id"] for r in records}
                    if sum(1 for r in records if r["set_id"] == sid) == 2
                ),
            }
            for split, records in (("train", train_records), ("val", val_records), ("test", test_records))
        },
        "avg_items": {
            split: round(float(np.mean([len(r["items"]) for r in records])), 3)
            for split, records in (("train", train_records), ("val", val_records), ("test", test_records))
        },
        "categories_test": dict(Counter(category_of(r, i, items) for r in test_records for i in r["items"])),
        "embedding_norms": {
            "count": int(len(norms)),
            "min": float(norms.min()),
            "mean": float(norms.mean()),
            "max": float(norms.max()),
            "dimension": int(next(iter(embeddings.values())).shape[0]),
        },
        "pairing_test": pairing_diagnostics(test_records, items),
        "rule_based_test": binary_metrics(test_y, test_rule_scores),
        "clip_cosine_test": binary_metrics(test_y, test_clip_scores),
        "rule_color_score_distribution": {
            "positive": distribution(test_rule_scores[test_y == 1]),
            "negative": distribution(test_rule_scores[test_y == 0]),
        },
    }

    # Existing trained checkpoint through the real inference wrapper path.
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.exists() and not args.skip_trained:
        from backend.models.compatibility import CompatibilityModel

        wrapper = CompatibilityModel(checkpoint_path=checkpoint_path, device=str(device))
        wrapper.load()
        if wrapper.is_loaded() and wrapper.model is not None:
            mask_info = mask_invariance(wrapper.model, device)
            scores = np.array(
                [
                    wrapper.score_outfit(
                        [full_test.examples[i]["emb"][j] for j in range(len(full_test.examples[i]["emb"]))],
                        [category_of(full_test.records[i], str(iid), items) for iid in full_test.records[i]["items"]],
                    )
                    for i in range(len(full_test))
                ]
            )
            # Evaluate the same checkpoint directly on padded batches too.
            loader = make_loader(full_test, batch_size=128, shuffle=False)
            direct_y, direct_scores = predict(wrapper.model.to(device), loader, device)
            report["trained_models"]["existing_checkpoint"] = {
                "path": str(checkpoint_path),
                "wrapper_loaded": True,
                "mask_invariance": mask_info,
                "test_metrics_wrapper": binary_metrics(test_y, scores),
                "test_metrics_batched": binary_metrics(direct_y, direct_scores),
                "score_distribution": {
                    "positive": distribution(direct_scores[direct_y == 1]),
                    "negative": distribution(direct_scores[direct_y == 0]),
                },
                "history": checkpoint_history(checkpoint_path),
            }
            train_eval = make_loader(OutfitDataset(train_records, embeddings, items, limit=4000, seed=1), 128, False)
            val_eval = make_loader(OutfitDataset(val_records, embeddings, items, limit=1000, seed=2), 128, False)
            ty, ts = predict(wrapper.model, train_eval, device)
            vy, vs = predict(wrapper.model, val_eval, device)
            report["trained_models"]["existing_checkpoint"]["train_subset_metrics"] = binary_metrics(ty, ts)
            report["trained_models"]["existing_checkpoint"]["val_subset_metrics"] = binary_metrics(vy, vs)
        else:
            report["trained_models"]["existing_checkpoint"] = {
                "wrapper_loaded": False,
                "error": wrapper.load_error,
            }
    else:
        report["trained_models"]["existing_checkpoint"] = {"available": False}

    report["baselines"] = run_baselines(train_subset, full_test, items)

    if not args.skip_trained:
        train_loader = make_loader(train_subset, args.batch_size, True)
        val_loader = make_loader(val_subset, args.batch_size, False)
        test_loader = make_loader(full_test, 128, False)
        use_amp = device.type == "cuda"
        for name, model in (
            ("mlp_mean", MeanMLP()),
            ("transformer_no_cross", TransformerNoCross()),
            ("transformer_cross", build_cross_model("cross")),
            ("transformer_cross_improved", build_cross_model("mean_std_gated_cross")),
        ):
            model = model.to(device)
            history, val_y, val_scores = train_model(
                model,
                train_loader,
                val_loader,
                device,
                epochs=args.epochs,
                lr=args.lr,
                use_amp=use_amp,
            )
            test_y_direct, test_scores = predict(model, test_loader, device)
            report["trained_models"][name] = {
                "train_samples": len(train_subset),
                "val_samples": len(val_subset),
                "epochs_run": len(history),
                "history": history,
                "val_metrics": binary_metrics(val_y, val_scores),
                "test_metrics": binary_metrics(test_y_direct, test_scores),
                "score_distribution": {
                    "positive": distribution(test_scores[test_y_direct == 1]),
                    "negative": distribution(test_scores[test_y_direct == 0]),
                },
            }

    if not args.skip_overfit:
        report["overfit"] = overfit_experiment(
            full_train, full_val, device, sample_size=128, steps=250, seed=args.seed
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps({
        "splits": report["splits"],
        "diagnostics": report["diagnostics"],
        "baselines": {k: v["roc_auc"] for k, v in report["baselines"].items()},
        "trained": {
            k: {
                "val_auc": v.get("val_metrics", {}).get("roc_auc"),
                "test_auc": v.get("test_metrics", v.get("test_metrics_batched", {})).get("roc_auc"),
            }
            for k, v in report["trained_models"].items()
        },
        "overfit": report["overfit"],
    }, indent=2))
    print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
