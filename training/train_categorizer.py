# training/train_categorizer.py
"""CNN categorizer training pipeline (Phase 4).

Fine-tunes ResNet18 or MobileNetV2 on ImageFolder-style fashion data and
writes a checkpoint that ``backend/models/categorizer.py`` can load.

Designed for offline local CUDA or Colab. Defaults are conservative for a
4 GB VRAM GPU: small batches, AMP, gradient accumulation, limited workers,
periodic latest checkpoints, and explicit resume. No model is trained during
API requests and no metrics are fabricated.

Usage:
    python training/train_categorizer.py \
        --data-root datasets/categorizer \
        --output backend/checkpoints/categorizer.pt
"""

from __future__ import annotations

import argparse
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
from torch import nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, models, transforms

CATEGORIES = ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(backbone: str, num_classes: int, unfreeze: str = "last") -> nn.Module:
    if backbone == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        for p in model.parameters():
            p.requires_grad = False
        if unfreeze == "all":
            for p in model.parameters():
                p.requires_grad = True
        elif unfreeze == "last":
            for block in list(model.features)[-4:]:
                for p in block.parameters():
                    p.requires_grad = True
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    if unfreeze == "all":
        for p in model.parameters():
            p.requires_grad = True
    elif unfreeze == "last":
        for p in model.layer4.parameters():
            p.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def make_scaler(enabled: bool):
    """Create a GradScaler across PyTorch versions."""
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


def canonicalize_classes(dataset) -> None:
    """Reorder an ImageFolder's classes/targets to match CATEGORIES.

    ``ImageFolder`` assigns class indices alphabetically, which would put
    Accessories at index 0. The API decodes logits in CATEGORIES order, so the
    dataset targets must be remapped or every prediction is mislabeled.
    """
    if dataset.classes == CATEGORIES:
        return
    old_order = [dataset.class_to_idx[name] for name in CATEGORIES]
    remap = {old: new for new, old in enumerate(old_order)}
    dataset.classes = list(CATEGORIES)
    dataset.class_to_idx = {name: i for i, name in enumerate(CATEGORIES)}
    dataset.samples = [(path, remap[target]) for path, target in dataset.samples]
    dataset.imgs = dataset.samples
    dataset.targets = [target for _, target in dataset.samples]


def limit_dataset(dataset, max_per_class: int, max_total: int, seed: int):
    """Return a deterministic per-class/total subset of an ImageFolder."""
    if max_per_class <= 0 and max_total <= 0:
        return dataset
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for idx, target in enumerate(dataset.targets):
        by_class.setdefault(int(target), []).append(idx)
    chosen: list[int] = []
    for indices in by_class.values():
        rng.shuffle(indices)
        chosen.extend(indices[:max_per_class] if max_per_class > 0 else indices)
    rng.shuffle(chosen)
    if max_total > 0:
        chosen = chosen[:max_total]
    return Subset(dataset, chosen)


def _subset_targets(ds) -> list[int]:
    if isinstance(ds, Subset):
        return [int(ds.dataset.targets[i]) for i in ds.indices]
    return [int(t) for t in ds.targets]


def _f1_stats(preds: list[int], targets: list[int], num_classes: int) -> tuple[float, list[float]]:
    f1s: list[float] = []
    for c in range(num_classes):
        tp = sum(1 for p, t in zip(preds, targets) if p == c and t == c)
        fp = sum(1 for p, t in zip(preds, targets) if p == c and t != c)
        fn = sum(1 for p, t in zip(preds, targets) if p != c and t == c)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / max(len(f1s), 1), f1s


def evaluate(model, loader, device, use_amp: bool):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []
    criterion = nn.CrossEntropyLoss()
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with amp_context(use_amp):
                logits = model(x)
                loss = criterion(logits.float(), y)
            loss_sum += loss.item() * x.size(0)
            preds = logits.argmax(1)
            correct += (preds == y).sum().item()
            total += x.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(y.cpu().tolist())
    macro_f1, per_class_f1 = _f1_stats(all_preds, all_targets, len(CATEGORIES))
    outer_idx = CATEGORIES.index("Outerwear")
    return (
        loss_sum / max(total, 1),
        correct / max(total, 1),
        macro_f1,
        per_class_f1[outer_idx],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the CNN wardrobe categorizer")
    parser.add_argument("--data-root", required=True, help="ImageFolder root with train/ and val/")
    parser.add_argument("--output", default="backend/checkpoints/categorizer.pt")
    parser.add_argument("--backbone", choices=["resnet18", "mobilenet_v2"], default="resnet18")
    parser.add_argument(
        "--unfreeze",
        choices=["none", "last", "all"],
        default="last",
        help="Which pretrained weights to fine-tune (default: last block)",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8, help="Small default for 4 GB VRAM")
    parser.add_argument("--accum-steps", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0 if sys.platform == "win32" else 2, help="Windows defaults to 0 to avoid spawn worker failures")
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--max-per-class", type=int, default=0, help="0 = no per-class cap")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--resume", default=None, help="Checkpoint to resume (.latest.pt by default)")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints and train fresh")
    parser.add_argument("--class-weighted", action="store_true", help="Use inverse-frequency^power class weights in CrossEntropyLoss")
    parser.add_argument("--balanced-sampler", action="store_true", help="Use WeightedRandomSampler on training set")
    parser.add_argument("--imbalance-power", type=float, default=0.5, help="Exponent for class weights/sampler (0.5 = sqrt inverse freq)")
    parser.add_argument("--strong-aug", action="store_true", help="Enable ColorJitter and RandomRotation augmentation")
    parser.add_argument("--select-by", choices=["val_acc", "macro_f1"], default="val_acc")
    parser.add_argument("--save-every", type=int, default=1, help="Keep a latest checkpoint every N epochs")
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

    root = Path(args.data_root)
    train_dir, val_dir = root / "train", root / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(f"Expected {train_dir} and {val_dir} to exist")

    aug_list = [
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    if args.strong_aug:
        aug_list.extend([
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        ])
    aug_list.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tfm_train = transforms.Compose(aug_list)
    tfm_eval = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(str(train_dir), transform=tfm_train)
    val_ds = datasets.ImageFolder(str(val_dir), transform=tfm_eval)
    missing = [c for c in CATEGORIES if c not in train_ds.class_to_idx]
    if missing:
        raise ValueError(f"Missing category folders in train/: {missing}")
    if sorted(train_ds.classes) != sorted(CATEGORIES):
        raise ValueError(f"train classes {train_ds.classes} do not match {CATEGORIES}")
    if sorted(val_ds.classes) != sorted(CATEGORIES):
        raise ValueError(f"val classes {val_ds.classes} do not match {CATEGORIES}")
    canonicalize_classes(train_ds)
    canonicalize_classes(val_ds)

    train_ds = limit_dataset(train_ds, args.max_per_class, args.max_train_samples, args.seed)
    val_ds = limit_dataset(val_ds, args.max_per_class, args.max_val_samples, args.seed + 1)
    loader_kwargs = dict(
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda" and not args.no_pin_memory),
        persistent_workers=args.num_workers > 0,
    )
    train_targets = _subset_targets(train_ds)
    counts = np.bincount(train_targets, minlength=len(CATEGORIES)).astype(np.float64)
    counts = np.maximum(counts, 1.0)

    sampler = None
    if args.balanced_sampler:
        inv = (1.0 / counts) ** args.imbalance_power
        sample_weights = torch.as_tensor([inv[t] for t in train_targets], dtype=torch.double)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_targets), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    model = build_model(args.backbone, len(CATEGORIES), args.unfreeze).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=args.lr)
    if args.class_weighted:
        raw_w = (counts.sum() / (len(CATEGORIES) * counts)) ** args.imbalance_power
        norm_w = raw_w / raw_w.mean()
        class_weights = torch.as_tensor(norm_w, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    out = Path(args.output)
    latest = out.with_name(out.stem + ".latest.pt")
    start_epoch = 1
    best_acc = -1.0
    best_state: Optional[dict] = None
    history: list[dict] = []

    resume_path = None if args.no_resume else (Path(args.resume) if args.resume else (latest if latest.exists() else out))
    if resume_path is not None and resume_path.exists():
        payload = torch.load(resume_path, map_location=device)
        resumed_backbone = payload.get("backbone", args.backbone)
        if resumed_backbone != args.backbone:
            raise ValueError(
                f"Checkpoint backbone '{resumed_backbone}' does not match --backbone '{args.backbone}'"
            )
        model.load_state_dict(payload["model_state_dict"])
        if "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if "scaler_state_dict" in payload:
            try:
                scaler.load_state_dict(payload["scaler_state_dict"])
            except Exception:  # noqa: BLE001 - state may come from AMP-disabled run
                pass
        start_epoch = int(payload.get("epoch", 0)) + 1
        best_acc = float(payload.get("best_acc", -1.0))
        best_state = payload.get("best_state")
        history = list(payload.get("history", []))
        print(f"Resumed from {resume_path} at epoch {start_epoch}")

    if best_state is None:
        best_state = cpu_state(model)

    config = {
        "categories": CATEGORIES,
        "class_to_idx": {name: i for i, name in enumerate(CATEGORIES)},
        "backbone": args.backbone,
        "unfreeze": args.unfreeze,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "accum_steps": args.accum_steps,
        "lr": args.lr,
        "amp": use_amp,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        seen = 0
        steps = len(train_loader)
        for step, (x, y) in enumerate(train_loader, start=1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with amp_context(use_amp):
                logits = model(x)
                loss = criterion(logits.float(), y)
            running += loss.item() * x.size(0)
            seen += x.size(0)
            scaler.scale(loss / args.accum_steps).backward()
            if step % args.accum_steps == 0 or step == steps:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        train_loss = running / max(seen, 1)
        val_loss, val_acc, val_macro_f1, val_outer_f1 = evaluate(model, val_loader, device, use_amp)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_macro_f1,
            "val_outerwear_f1": val_outer_f1,
        })
        print(
            f"epoch {epoch}/{args.epochs}: train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"val_macro_f1={val_macro_f1:.4f} val_outerwear_f1={val_outer_f1:.4f}"
        )

        metric = val_macro_f1 if args.select_by == "macro_f1" else val_acc
        improved = metric > best_acc
        if improved:
            best_acc = metric
            best_state = cpu_state(model)
        latest_payload = {
            "model_state_dict": cpu_state(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "best_acc": best_acc,
            "best_state": best_state,
            "history": history,
            **config,
        }
        if args.save_every > 0 and epoch % args.save_every == 0:
            save_checkpoint(latest, latest_payload)
        save_checkpoint(out, {
            "model_state_dict": best_state,
            "best_val_acc": best_acc,
            "history": history,
            "epoch": epoch,
            **config,
        })

    print(f"Saved checkpoint to {out} (best_val_acc={best_acc:.4f})")
    print(f"Latest recovery checkpoint: {latest}")


if __name__ == "__main__":
    main()
    # Windows + Python 3.15 + CUDA can fault during interpreter teardown after
    # a completed run. Flush output and exit cleanly; checkpoints are already
    # written, so this does not hide training failures (those raise earlier).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
