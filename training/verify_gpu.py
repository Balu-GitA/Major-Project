# training/verify_gpu.py
"""Verify the local CUDA training environment for all three model families.

Checks:
- torch/torchvision versions and CUDA build
- torch.cuda.is_available(), device name and compute capability
- a GPU tensor operation
- ResNet18 forward pass (weights=None, no download)
- OpenAI CLIP encode_image forward pass (weights downloaded/cached)
- Transformer compatibility model forward pass

Usage:
    .venv-gpu\\Scripts\\python.exe training\\verify_gpu.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torchvision import models

REPORT = {"generated_at": datetime.now(timezone.utc).isoformat(), "checks": {}}


def record(name: str, ok: bool, detail: dict) -> None:
    REPORT["checks"][name] = {"ok": ok, **detail}
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}: {json.dumps(detail)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUDA PyTorch training readiness")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-clip", action="store_true", help="Skip CLIP weight download/forward")
    args = parser.parse_args()

    import torchvision

    record("torch", True, {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_build": torch.version.cuda,
    })

    available = torch.cuda.is_available()
    requested = torch.device(args.device)
    usable = available and (requested.type != "cuda" or torch.cuda.device_count() > 0)
    detail = {
        "requested": args.device,
        "cuda_available": available,
        "device_count": torch.cuda.device_count() if available else 0,
    }
    if usable and requested.type == "cuda":
        idx = requested.index or 0
        detail["name"] = torch.cuda.get_device_name(idx)
        detail["capability"] = list(torch.cuda.get_device_capability(idx))
    record("cuda", usable, detail)
    if not usable:
        print(json.dumps(REPORT, indent=2))
        return 2

    try:
        a = torch.randn(64, 64, device=requested)
        b = torch.randn(64, 64, device=requested)
        c = (a @ b).sum().item()
        record("tensor_op", bool(abs(c) > 0), {"device": str(requested), "sum_sample": round(c, 4)})
    except Exception as exc:  # noqa: BLE001
        record("tensor_op", False, {"error": str(exc)})
        return 3

    try:
        cnn = models.resnet18(weights=None).to(requested).eval()
        x = torch.randn(2, 3, 224, 224, device=requested)
        with torch.inference_mode():
            y = cnn(x)
        record("cnn_forward", tuple(y.shape) == (2, 1000), {"output_shape": list(y.shape)})
    except Exception as exc:  # noqa: BLE001
        record("cnn_forward", False, {"error": str(exc)})

    if not args.skip_clip:
        try:
            import clip  # type: ignore

            model, preprocess = clip.load("ViT-B/32", device=requested, jit=False)
            model.eval()
            x = torch.randn(1, 3, 224, 224, device=requested)
            if next(model.parameters()).dtype == torch.float16:
                x = x.half()
            with torch.inference_mode():
                feat = model.encode_image(x)
            record("clip_forward", tuple(feat.shape) == (1, 512), {
                "output_shape": list(feat.shape),
                "dtype": str(feat.dtype),
            })
        except Exception as exc:  # noqa: BLE001
            record("clip_forward", False, {"error": str(exc)})

    try:
        from backend.models.compatibility import OutfitCompatibilityModel

        transformer = OutfitCompatibilityModel().to(requested).eval()
        emb = torch.randn(2, 4, 512, device=requested)
        cat = torch.zeros(2, 4, dtype=torch.long, device=requested)
        mask = torch.zeros(2, 4, dtype=torch.bool, device=requested)
        with torch.inference_mode():
            score = transformer(emb, cat, mask)
        ok = tuple(score.shape) == (2,) and bool(torch.isfinite(score).all())
        record("transformer_forward", ok, {"output_shape": list(score.shape)})
    except Exception as exc:  # noqa: BLE001
        record("transformer_forward", False, {"error": str(exc)})

    ok = all(v["ok"] for v in REPORT["checks"].values())
    REPORT["status"] = "PASSED" if ok else "FAILED"
    print(json.dumps(REPORT, indent=2))
    return 0 if ok else 4


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
