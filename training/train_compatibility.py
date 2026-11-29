# training/train_compatibility.py
"""Transformer compatibility training pipeline (Phase 6).

Trains OutfitCompatibilityModel on positive/negative outfit samples.
Designed for Google Colab or local CUDA. Saves a checkpoint loadable by
`backend/models/compatibility.py`.

Expected input: JSONL lines with {"label": 0|1, "items": ["set_idx", ...]}
and an embeddings file mapping item id -> embedding (from extract_embeddings.py).

No training during API requests. No fabricated metrics.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from backend.models.compatibility import CATEGORIES, CATEGORY_TO_IDX, OutfitCompatibilityModel


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class OutfitDataset(Dataset):
    def __init__(self, records, emb_map, max_items=8):
        self.records = records
        self.emb_map = emb_map
        self.max_items = max_items

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        ids = rec["items"][: self.max_items]
        embs = []
        cats = []
        for item_id in ids:
            e = self.emb_map.get(item_id)
            if e is None:
                continue
            embs.append(e)
            cats.append(rec.get("categories", {}).get(item_id, "Other"))
        if not embs:
            embs = [np.zeros(512, dtype=np.float32)]
            cats = ["Other"]
        return (
            np.stack(embs).astype(np.float32),
            np.array([CATEGORY_TO_IDX.get(c, CATEGORY_TO_IDX["Other"]) for c in cats], dtype=np.int64),
            np.array(rec["label"], dtype=np.float32),
        )


def collate(batch):
    max_n = max(x[0].shape[0] for x in batch)
    bsz = len(batch)
    emb = torch.zeros(bsz, max_n, 512)
    cat = torch.zeros(bsz, max_n, dtype=torch.long)
    mask = torch.ones(bsz, max_n, dtype=torch.bool)  # True = padding
    y = torch.zeros(bsz)
    for i, (e, c, label) in enumerate(batch):
        n = e.shape[0]
        emb[i, :n] = torch.from_numpy(e)
        cat[i, :n] = torch.from_numpy(c)
        mask[i, :n] = False
        y[i] = torch.from_numpy(label)
    return emb, cat, mask, y


def load_embeddings(path: Path):
    emb_map = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        vec = np.frombuffer(base64.b64decode(rec["embedding_b64"]), dtype=np.float32)
        emb_map[rec["id"]] = vec
    return emb_map


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="compatibility_train.jsonl")
    parser.add_argument("--val", required=True, help="compatibility_val.jsonl")
    parser.add_argument("--embeddings", required=True, help="embeddings.jsonl from extract_embeddings")
    parser.add_argument("--output", default="backend/checkpoints/compatibility.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    emb_map = load_embeddings(Path(args.embeddings))
    train_records = [json.loads(l) for l in Path(args.train).read_text(encoding="utf-8").splitlines() if l.strip()]
    val_records = [json.loads(l) for l in Path(args.val).read_text(encoding="utf-8").splitlines() if l.strip()]

    train_loader = DataLoader(OutfitDataset(train_records, emb_map), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(OutfitDataset(val_records, emb_map), batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = OutfitCompatibilityModel().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCELoss()

    best_val = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for emb, cat, mask, y in train_loader:
            emb, cat, mask, y = emb.to(device), cat.to(device), mask.to(device), y.to(device)
            opt.zero_grad()
            pred = model(emb, cat, mask)
            loss = criterion(pred, y)
            loss.backward()
            opt.step()
        model.eval()
        val_loss = 0.0
        n = 0
        with torch.no_grad():
            for emb, cat, mask, y in val_loader:
                emb, cat, mask, y = emb.to(device), cat.to(device), mask.to(device), y.to(device)
                pred = model(emb, cat, mask)
                val_loss += criterion(pred, y).item() * y.size(0)
                n += y.size(0)
        val_loss /= max(n, 1)
        print(f"epoch {epoch}: val_loss={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "config": {"input_dim": 512, "d_model": 256, "nhead": 8, "num_layers": 2, "dim_feedforward": 512, "dropout": 0.1},
            "best_val_loss": best_val,
            "seed": args.seed,
            "categories": CATEGORIES,
        },
        out,
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
