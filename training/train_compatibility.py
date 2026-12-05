# training/train_compatibility.py
"""Transformer compatibility training pipeline (Phase 6).

Trains ``OutfitCompatibilityModel`` on positive/negative outfit samples whose
item embeddings were extracted offline with CLIP. Saves checkpoints loadable by
``backend/models/compatibility.py``.

Defaults are conservative for a 4 GB VRAM GPU: small batches, AMP, gradient
accumulation, latest-checkpoint recovery, and explicit resume.

Expected input JSONL:
    {"label": 0|1, "items": ["<set>_<idx>", ...],
     "categories": {"<set>_<idx>": "Tops", ...}}

No training happens during API requests. No metrics are fabricated.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.models.compatibility import CATEGORIES, CATEGORY_TO_IDX, OutfitCompatibilityModel

DEFAULT_CONFIG = {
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
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:  # pragma: no cover - older torch API
        return torch.amp.GradScaler(enabled=enabled)


def amp_context(enabled: bool):
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)


def cpu_state(model: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


class OutfitDataset(Dataset):
    def __init__(
        self,
        records,
        emb_map,
        max_items: int = 8,
        min_items: int = 2,
        allow_missing_embeddings: bool = False,
        limit: int = 0,
        seed: int = 42,
    ):
        usable = []
        skipped = 0
        for rec in records:
            ids = list(rec.get("items", []))[:max_items]
            if len(ids) < min_items:
                skipped += 1
                continue
            if not allow_missing_embeddings and any(item_id not in emb_map for item_id in ids):
                skipped += 1
                continue
            usable.append(rec)
        if limit > 0:
            rng = random.Random(seed)
            rng.shuffle(usable)
            usable = usable[:limit]
        self.records = usable
        self.emb_map = emb_map
        self.max_items = max_items
        self.allow_missing_embeddings = allow_missing_embeddings
        self.skipped = skipped

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        ids = list(rec["items"])[: self.max_items]
        embs, cats = [], []
        for item_id in ids:
            e = self.emb_map.get(item_id)
            if e is None:
                if not self.allow_missing_embeddings:
                    continue
                e = np.zeros(512, dtype=np.float32)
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


def load_embeddings(path: Path) -> dict:
    emb_map = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        vec = np.frombuffer(base64.b64decode(rec["embedding_b64"]), dtype=np.float32)
        emb_map[str(rec["id"])] = vec
    return emb_map


def load_records(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Transformer compatibility model")
    parser.add_argument("--train", required=True, help="compatibility_train.jsonl")
    parser.add_argument("--val", required=True, help="compatibility_val.jsonl")
    parser.add_argument("--embeddings", required=True, help="embeddings.jsonl from extract_embeddings.py")
    parser.add_argument("--output", default="backend/checkpoints/compatibility.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16, help="Small default for 4 GB VRAM")
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0 if sys.platform == "win32" else 2, help="Windows defaults to 0 to avoid spawn worker failures")
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--max-items", type=int, default=8)
    parser.add_argument("--min-items", type=int, default=2)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--allow-missing-embeddings", action="store_true")
    parser.add_argument("--resume", default=None, help="Checkpoint to resume (.latest.pt by default)")
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument(
        "--pooling",
        choices=["cross", "mean_std", "mean_std_gated_cross"],
        default="mean_std_gated_cross",
        help="Outfit pooling: cross-attention only, mean+std, or gated mean+std+cross",
    )
    parser.add_argument("--category-scale", type=float, default=0.1)
    parser.add_argument("--category-init-std", type=float, default=0.02)
    parser.add_argument("--gate-init", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=4, help="Early-stop epochs without val-AUC improvement")
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true", default=True)
    amp_group.add_argument("--no-amp", dest="amp", action="store_false")
    args = parser.parse_args()

    if args.batch_size < 1 or args.accum_steps < 1:
        raise ValueError("--batch-size and --accum-steps must be >= 1")

    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = make_scaler(use_amp)

    emb_map = load_embeddings(Path(args.embeddings))
    train_records = load_records(Path(args.train))
    val_records = load_records(Path(args.val))
    dataset_kwargs = dict(
        emb_map=emb_map,
        max_items=args.max_items,
        min_items=args.min_items,
        allow_missing_embeddings=args.allow_missing_embeddings,
    )
    train_ds = OutfitDataset(
        train_records, limit=args.max_train_samples, seed=args.seed, **dataset_kwargs
    )
    val_ds = OutfitDataset(
        val_records, limit=args.max_val_samples, seed=args.seed + 1, **dataset_kwargs
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            "No usable samples after embedding filtering. Check --embeddings ids and "
            "--allow-missing-embeddings."
        )
    print(
        f"usable samples: train={len(train_ds)} (skipped {train_ds.skipped}), "
        f"val={len(val_ds)} (skipped {val_ds.skipped}), embeddings={len(emb_map)}"
    )

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda" and not args.no_pin_memory),
        persistent_workers=args.num_workers > 0,
        collate_fn=collate,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "pooling": args.pooling,
            "category_scale": args.category_scale,
            "category_init_std": args.category_init_std,
            "gate_init": args.gate_init,
        }
    )
    model = OutfitCompatibilityModel(**config).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCELoss()

    out = Path(args.output)
    latest = out.with_name(out.stem + ".latest.pt")
    start_epoch = 1
    best_val = float("inf")
    best_auc = -1.0
    best_state: Optional[dict] = None
    history: list[dict] = []
    stale_epochs = 0

    resume_path = Path(args.resume) if args.resume else (latest if latest.exists() else out)
    if resume_path.exists():
        payload = torch.load(resume_path, map_location=device)
        saved_cfg = payload.get("config", {})
        config = {**config, **saved_cfg}
        model = OutfitCompatibilityModel(**config).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        model.load_state_dict(payload["model_state_dict"])
        if "optimizer_state_dict" in payload:
            opt.load_state_dict(payload["optimizer_state_dict"])
        if "scaler_state_dict" in payload:
            try:
                scaler.load_state_dict(payload["scaler_state_dict"])
            except Exception:  # noqa: BLE001
                pass
        start_epoch = int(payload.get("epoch", 0)) + 1
        best_val = float(payload.get("best_val_loss", float("inf")))
        best_auc = float(payload.get("best_val_auc", -1.0))
        best_state = payload.get("best_state")
        history = list(payload.get("history", []))
        print(f"Resumed from {resume_path} at epoch {start_epoch}")

    if best_state is None:
        best_state = cpu_state(model)

    run_config = {
        **config,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "accum_steps": args.accum_steps,
        "lr": args.lr,
        "amp": use_amp,
        "max_items": args.max_items,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        steps = len(train_loader)
        running = 0.0
        seen = 0
        for step, (emb, cat, mask, y) in enumerate(train_loader, start=1):
            emb = emb.to(device, non_blocking=True)
            cat = cat.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with amp_context(use_amp):
                pred = model(emb, cat, mask)
            # BCE with a sigmoid output is not autocast-safe; compute the loss
            # in fp32 outside the autocast region.
            loss = criterion(pred.float(), y)
            running += loss.item() * y.size(0)
            seen += y.size(0)
            scaler.scale(loss / args.accum_steps).backward()
            if step % args.accum_steps == 0 or step == steps:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        train_loss = running / max(seen, 1)

        model.eval()
        val_loss = 0.0
        n = 0
        val_predictions = []
        val_labels = []
        with torch.inference_mode():
            for emb, cat, mask, y in val_loader:
                emb = emb.to(device, non_blocking=True)
                cat = cat.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with amp_context(use_amp):
                    pred = model(emb, cat, mask)
                loss = criterion(pred.float(), y)
                val_loss += loss.item() * y.size(0)
                n += y.size(0)
                val_predictions.append(pred.detach().float().cpu().numpy())
                val_labels.append(y.detach().cpu().numpy())
        val_loss /= max(n, 1)
        val_pred = np.concatenate(val_predictions)
        val_true = np.concatenate(val_labels)
        val_acc = float(((val_pred >= 0.5) == val_true).mean())
        val_auc = float(roc_auc_score(val_true, val_pred))
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_auc": val_auc,
        })
        print(
            f"epoch {epoch}/{args.epochs}: train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_auc={val_auc:.4f}"
        )

        improved = val_auc > best_auc
        if improved:
            best_auc = val_auc
            best_val = val_loss
            best_state = cpu_state(model)
            stale_epochs = 0
        else:
            stale_epochs += 1
        latest_payload = {
            "model_state_dict": cpu_state(model),
            "optimizer_state_dict": opt.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val,
            "best_val_auc": best_auc,
            "best_state": best_state,
            "history": history,
            "config": config,
            "seed": args.seed,
            "categories": CATEGORIES,
        }
        if args.save_every > 0 and epoch % args.save_every == 0:
            save_checkpoint(latest, latest_payload)
        save_checkpoint(out, {
            "model_state_dict": best_state,
            "config": config,
            "best_val_loss": best_val,
            "best_val_auc": best_auc,
            "history": history,
            "epoch": epoch,
            "seed": args.seed,
            "categories": CATEGORIES,
            **{k: v for k, v in run_config.items() if k not in config},
        })
        if args.patience > 0 and stale_epochs >= args.patience:
            print(f"Early stopping after {stale_epochs} epochs without val-AUC improvement")
            break

    print(f"Saved {out} (best_val_loss={best_val:.4f} best_val_auc={best_auc:.4f})")
    print(f"Latest recovery checkpoint: {latest}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
