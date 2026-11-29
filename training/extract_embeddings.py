# training/extract_embeddings.py
"""CLIP embedding extraction (Phase 5).

Extracts and L2-normalizes 512-dim CLIP embeddings for images in a directory
or for Polyvore item images. Outputs a JSONL file mapping image/item id to an
embedding (base64 float32) for offline processing. Backend inference stores
embeddings in SQLite via `backend/models/embedder.py`.

Usage:
    python training/extract_embeddings.py --images backend/data/wardrobe_images --output datasets/processed/embeddings.jsonl
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, help="Directory of images")
    parser.add_argument("--output", default="datasets/processed/embeddings.jsonl")
    parser.add_argument("--model", default="ViT-B/32")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    import clip  # type: ignore
    from PIL import Image

    device = torch.device(args.device)
    model, preprocess = clip.load(args.model, device=device, jit=False)
    model.eval()

    image_dir = Path(args.images)
    paths = [p for p in image_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with out.open("w", encoding="utf-8") as f:
        for path in paths:
            try:
                image = Image.open(path).convert("RGB")
                tensor = preprocess(image).unsqueeze(0).to(device)
                with torch.no_grad():
                    feat = model.encode_image(tensor)
                    feat = feat / feat.norm(dim=-1, keepdim=True)
                vec = feat[0].detach().cpu().numpy().astype(np.float32)
                rec = {
                    "path": str(path),
                    "id": path.stem,
                    "embedding_b64": base64.b64encode(vec.tobytes()).decode("ascii"),
                    "dim": int(vec.shape[0]),
                }
                f.write(json.dumps(rec) + "\n")
                count += 1
            except Exception as exc:  # noqa: BLE001
                print(f"skip {path}: {exc}")
    print(f"Wrote {count} embeddings to {out}")


if __name__ == "__main__":
    main()
