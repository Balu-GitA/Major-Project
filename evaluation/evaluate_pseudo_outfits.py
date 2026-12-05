"""Weak-supervision evaluation on held-out pseudo-outfits.

The fashion product catalog has no human outfit labels, so this is **not** the
Polyvore FITB or CP-AUC benchmark. Positives/negatives were composed by
``training/build_pseudo_outfits.py`` from catalog metadata; metrics describe
how well the model separates those heuristic labels and must always be
reported with that caveat.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.common import load_checkpoint_model, load_embeddings


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based ROC AUC (handles ties by average rank)."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    pos = labels == 1
    neg = ~pos
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos = ranks[pos].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_records(path: Path, limit: int = 0) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
            if limit and len(records) >= limit:
                break
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Weak-supervision pseudo-outfit evaluation")
    parser.add_argument("--records", type=Path, required=True, help="compatibility_test.jsonl")
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = {
        "evaluation": "PSEUDO_OUTFIT_WEAK_SUPERVISION",
        "status": "PENDING",
        "label_source": "heuristic pseudo-outfits from catalog metadata",
        "warning": (
            "Not Polyvore FITB/CP-AUC. Labels are rule-generated, not human-curated. "
            "Report as a weak-supervision sanity check only."
        ),
        "date": datetime.now(timezone.utc).isoformat(),
        "records": str(args.records),
        "embeddings": str(args.embeddings),
        "checkpoint": str(args.checkpoint),
        "metrics": None,
        "blockers": [],
    }

    blockers = []
    for path, label in (
        (args.records, "compatibility records"),
        (args.embeddings, "embeddings"),
        (args.checkpoint, "checkpoint"),
    ):
        if not path.exists():
            blockers.append(f"{label} not found: {path}")
    if blockers:
        report["blockers"] = blockers
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 2

    emb_map = load_embeddings(args.embeddings)
    model = load_checkpoint_model(args.checkpoint, args.device)
    records = load_records(args.records, args.limit)

    labels, scores = [], []
    skipped = 0
    for rec in records:
        ids = [str(i) for i in rec.get("items", [])]
        embs = [emb_map.get(i) for i in ids]
        if any(e is None for e in embs):
            skipped += 1
            continue
        cats = [rec.get("categories", {}).get(i, "Other") for i in ids]
        score = model.score_outfit(embs, cats)
        if score is None:
            skipped += 1
            continue
        labels.append(int(rec["label"]))
        scores.append(float(score))

    if not labels:
        report["blockers"] = ["No records could be scored (missing embeddings or checkpoint issue)"]
        report["skipped"] = skipped
    else:
        y = np.asarray(labels, dtype=np.int64)
        s = np.asarray(scores, dtype=np.float64)
        report["status"] = "PASSED"
        report["scored"] = len(labels)
        report["skipped"] = skipped
        report["metrics"] = {
            "roc_auc": roc_auc(y, s),
            "accuracy_at_0_5": float(((s >= 0.5) == (y == 1)).mean()),
            "mean_positive_score": float(s[y == 1].mean()) if (y == 1).any() else None,
            "mean_negative_score": float(s[y == 0].mean()) if (y == 0).any() else None,
            "positives": int((y == 1).sum()),
            "negatives": int((y == 0).sum()),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASSED" else 2


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
