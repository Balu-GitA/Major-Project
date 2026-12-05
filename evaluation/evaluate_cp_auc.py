"""Compatibility Prediction AUC evaluation (Phase 10).

Real offline evaluation using the trained compatibility checkpoint and CLIP
embeddings from the validated image root. Samples with missing
embeddings are skipped and counted; metrics reflect only scored samples.

Usage:
    python evaluation/evaluate_cp_auc.py \
        --dataset datasets/polyvore \
        --images "<image-root>" \
        --embeddings datasets/processed/embeddings.jsonl \
        --checkpoint backend/checkpoints/compatibility.pt \
        --output evaluation/results/cp_auc.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.common import (build_category_map, load_checkpoint_model,
                               load_embeddings, score_outfit)


def load_cp(path: Path) -> List[Tuple[int, List[str]]]:
    records: List[Tuple[int, List[str]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        try:
            label = int(parts[0])
        except ValueError:
            continue
        records.append((label, parts[1:]))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Compatibility prediction AUC evaluation")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = {
        "evaluation": "CP_AUC",
        "status": "PENDING",
        "date": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.dataset),
        "images": str(args.images),
        "embeddings": str(args.embeddings),
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "metrics": None,
        "blockers": [],
    }

    blockers: list[str] = []
    cp_path = args.dataset / "fashion_compatibility_prediction.txt"
    cp_alt = args.dataset / "fashion-compatibility-prediction.txt"
    if not cp_path.exists() and not cp_alt.exists():
        blockers.append(f"CP file not found: {cp_path} (or {cp_alt})")
    if not args.checkpoint.exists():
        blockers.append(f"Checkpoint not found: {args.checkpoint}")
    if not args.images.exists():
        blockers.append(f"Image root not found: {args.images}")
    if not args.embeddings.exists():
        blockers.append(f"Embeddings not found: {args.embeddings}")
    if blockers:
        report["blockers"] = blockers
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 2

    try:
        from sklearn.metrics import roc_auc_score

        source = cp_path if cp_path.exists() else cp_alt
        records = load_cp(source)
        if args.limit > 0:
            records = records[: args.limit]
        model = load_checkpoint_model(args.checkpoint, args.device)
        emb_map = load_embeddings(args.embeddings)
        cat_map = build_category_map(args.dataset, args.images)

        labels, scores = [], []
        skipped = 0
        for label, ids in records:
            score = score_outfit(model, emb_map, cat_map, ids)
            if score is None:
                skipped += 1
                continue
            labels.append(label)
            scores.append(float(score))

        if not labels or len(set(labels)) < 2:
            report["status"] = "BLOCKED"
            report["blockers"] = ["AUC requires both positive and negative scored samples"]
            report["metrics"] = {"scored": len(labels), "skipped": skipped}
        else:
            report["status"] = "PASSED"
            report["metrics"] = {
                "auc": float(roc_auc_score(labels, scores)),
                "scored": len(labels),
                "skipped": skipped,
                "total_samples": len(records),
                "positive": labels.count(1),
                "negative": labels.count(0),
            }
    except Exception as exc:  # noqa: BLE001
        report["status"] = "FAILED"
        report["blockers"] = [f"Evaluation error: {exc}"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASSED" else 2


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
