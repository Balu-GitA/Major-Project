# training/extract_embeddings.py
"""CLIP embedding extraction (Phase 5).

Extracts and L2-normalizes 512-dim CLIP ViT-B/32 embeddings for images in a
directory (official Polyvore ``<set>/<index>.jpg`` or category
folders) and writes JSONL records mapping item id -> base64 float32 vector.

The extractor is offline-only. It supports a batch size suitable for 4 GB GPUs,
id filtering, and resume from a partially written output file.

Usage:
    python training/extract_embeddings.py --images <image-dir> \
        --output datasets/processed/embeddings.jsonl
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional, Set

import numpy as np
import torch

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_id_filter(path: Optional[str]) -> Optional[Set[str]]:
    """Load a JSON list or JSONL ``id`` records used to restrict extraction."""
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"IDs file not found: {p}")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return set()
    if text.startswith("["):
        return {str(value) for value in json.loads(text)}
    ids: Set[str] = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if isinstance(rec, dict) and "id" in rec:
            ids.add(str(rec["id"]))
        else:
            ids.add(str(rec))
    return ids


def existing_ids(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    ids: Set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ids.add(str(json.loads(line)["id"]))
        except Exception:  # noqa: BLE001 - ignore a truncated final record
            continue
    return ids


def item_id_for_path(path: Path, image_root: Path) -> str:
    """Return metadata item id for both official and category-folder layouts."""
    parent = path.parent.name
    stem = path.stem
    if parent and parent != image_root.name and parent.isdigit() and stem.isdigit():
        return f"{parent}_{stem}"
    return stem


def iter_image_paths(image_root: Path, wanted: Optional[Set[str]], limit: int) -> List[Path]:
    paths: List[Path] = []
    for path in sorted(image_root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        if wanted is not None and item_id_for_path(path, image_root) not in wanted:
            continue
        paths.append(path)
        if limit > 0 and len(paths) >= limit:
            break
    return paths


def encode_batch(model, preprocess, tensors: torch.Tensor, device: torch.device) -> np.ndarray:
    dtype = next(model.parameters()).dtype
    if device.type == "cuda" and dtype == torch.float16:
        tensors = tensors.half()
    with torch.no_grad():
        feats = model.encode_image(tensors)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.detach().float().cpu().numpy().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CLIP image embeddings offline")
    parser.add_argument("--images", required=True, help="Directory of images")
    parser.add_argument("--output", default="datasets/processed/embeddings.jsonl")
    parser.add_argument("--model", default="ViT-B/32")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=0, help="0 = 8 on CUDA, 1 on CPU")
    parser.add_argument("--ids-file", default=None, help="JSON list or JSONL ids to extract")
    parser.add_argument("--resume", action="store_true", help="Skip ids already present in output")
    parser.add_argument("--limit", type=int, default=0, help="Stop after N images (0 = all)")
    args = parser.parse_args()

    import clip  # type: ignore
    from PIL import Image

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    batch_size = args.batch_size or (8 if device.type == "cuda" else 1)
    if batch_size < 1:
        raise ValueError("--batch-size must be >= 1")

    image_root = Path(args.images)
    if not image_root.exists():
        raise FileNotFoundError(f"Image directory not found: {image_root}")
    wanted = load_id_filter(args.ids_file)
    paths = iter_image_paths(image_root, wanted, args.limit)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = existing_ids(out) if args.resume else set()
    mode = "a" if args.resume and out.exists() else "w"
    if mode == "a":
        done_before = len(done)
    else:
        done_before = 0

    model, preprocess = clip.load(args.model, device=device, jit=False)
    model.eval()

    count = 0
    skipped = 0
    pending: List[tuple[Path, str]] = []
    with out.open(mode, encoding="utf-8") as f:
        def flush() -> None:
            nonlocal count, skipped
            if not pending:
                return
            tensors = []
            valid: List[tuple[Path, str]] = []
            for path, item_id in pending:
                try:
                    with Image.open(path) as img:
                        tensor = preprocess(img.convert("RGB"))
                    tensors.append(tensor)
                    valid.append((path, item_id))
                except Exception as exc:  # noqa: BLE001
                    skipped += 1
                    print(f"skip {path}: {exc}")
            if not tensors:
                pending.clear()
                return
            try:
                vectors = encode_batch(model, preprocess, torch.stack(tensors).to(device), device)
            except Exception as exc:  # noqa: BLE001 - retry individually on OOM/bad batch
                print(f"batch failed ({exc}); retrying one image at a time")
                for (path, item_id), tensor in zip(valid, tensors):
                    try:
                        vec = encode_batch(model, preprocess, tensor.unsqueeze(0).to(device), device)[0]
                    except Exception as inner:  # noqa: BLE001
                        skipped += 1
                        print(f"skip {path}: {inner}")
                        continue
                    _write_record(f, path, item_id, vec)
                    count += 1
                pending.clear()
                return
            for (path, item_id), vec in zip(valid, vectors):
                _write_record(f, path, item_id, vec)
                count += 1
            pending.clear()

        for path in paths:
            item_id = item_id_for_path(path, image_root)
            if item_id in done:
                continue
            pending.append((path, item_id))
            done.add(item_id)
            if len(pending) >= batch_size:
                flush()
        flush()

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "images_root": str(image_root),
        "output": str(out),
        "model": args.model,
        "device": str(device),
        "batch_size": batch_size,
        "requested": len(paths),
        "skipped_already_present": done_before,
        "written": count,
        "skipped_errors": skipped,
    }
    print(json.dumps(summary, indent=2))


def _write_record(f, path: Path, item_id: str, vec: np.ndarray) -> None:
    rec = {
        "path": str(path),
        "id": item_id,
        "embedding_b64": base64.b64encode(vec.tobytes()).decode("ascii"),
        "dim": int(vec.shape[0]),
    }
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
