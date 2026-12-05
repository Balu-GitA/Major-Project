"""Fill-In-The-Blank (FITB) accuracy evaluation (Phase 10).

Real offline evaluation using the trained compatibility checkpoint and the CLIP
embeddings extracted from the validated image root. Questions with
missing embeddings/categories are skipped and counted; no metrics are fabricated.

Usage:
    python evaluation/evaluate_fitb.py \
        --dataset datasets/polyvore \
        --images "<image-root>" \
        --embeddings datasets/processed/embeddings.jsonl \
        --checkpoint backend/checkpoints/compatibility.pt \
        --output evaluation/results/fitb.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.common import (build_category_map, load_checkpoint_model,
                               load_embeddings, score_outfit)


def main() -> int:
    parser = argparse.ArgumentParser(description="FITB accuracy evaluation")
    parser.add_argument("--dataset", type=Path, required=True, help="Polyvore metadata root")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained compatibility checkpoint")
    parser.add_argument("--images", type=Path, required=True, help="Image root")
    parser.add_argument("--embeddings", type=Path, required=True, help="CLIP embeddings JSONL")
    parser.add_argument("--split", default="test", help="Reported split label (FITB file is test)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate first N questions (0 = all)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = {
        "evaluation": "FITB",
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
    fitb_path = args.dataset / "fill_in_blank_test.json"
    alt_path = args.dataset / "fill_in_the_blank_test.json"
    if not fitb_path.exists() and not alt_path.exists():
        blockers.append(f"FITB file not found: {fitb_path} (or {alt_path})")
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
        model = load_checkpoint_model(args.checkpoint, args.device)
        emb_map = load_embeddings(args.embeddings)
        cat_map = build_category_map(args.dataset, args.images)
        source = fitb_path if fitb_path.exists() else alt_path
        questions = json.loads(source.read_text(encoding="utf-8"))
        if args.limit > 0:
            questions = questions[: args.limit]

        evaluated = 0
        correct = 0
        skipped = 0
        examples = []
        for idx, q in enumerate(questions):
            question = [str(x) for x in q.get("question", [])]
            answers = [str(x) for x in q.get("answers", [])]
            blank = int(q.get("blank_position", 0))
            if not question or not answers or not (1 <= blank <= len(question) + 1):
                skipped += 1
                continue
            scores = []
            for answer in answers:
                outfit_ids = question[: blank - 1] + [answer] + question[blank - 1 :]
                score = score_outfit(model, emb_map, cat_map, outfit_ids)
                if score is None:
                    break
                scores.append(float(score))
            if len(scores) != len(answers):
                skipped += 1
                continue
            predicted = max(range(len(scores)), key=lambda i: scores[i])
            hit = predicted == 0
            correct += int(hit)
            evaluated += 1
            if len(examples) < 20:
                examples.append({
                    "index": idx,
                    "correct": hit,
                    "predicted_answer": predicted,
                    "scores": [round(s, 6) for s in scores],
                })

        if evaluated == 0:
            report["status"] = "BLOCKED"
            report["blockers"] = ["No FITB questions had complete embeddings and categories"]
        else:
            report["status"] = "PASSED"
            report["metrics"] = {
                "accuracy": correct / evaluated,
                "correct": correct,
                "evaluated": evaluated,
                "skipped": skipped,
                "total_questions": len(questions),
            }
            report["examples"] = examples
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
