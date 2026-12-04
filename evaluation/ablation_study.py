"""Ablation study: weather/occasion conditioning (Phase 10).

Runs a fixed wardrobe fixture through the real recommendation service with and
without context. Metrics measure recommendation/score changes only; they are
not a substitute for compatibility accuracy and are never fabricated.

Usage:
    python evaluation/ablation_study.py \
        --wardrobe backend/data/wardrobe.db \
        --checkpoint backend/checkpoints/compatibility.pt \
        --output evaluation/results/ablation.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def signature(rec: dict) -> tuple:
    return tuple(int(item["item_id"]) for item in rec.get("items", []))


def summarize(recs: List[dict]) -> dict:
    scores = [float(r.get("compatibility_score", 0.0)) for r in recs]
    sources: Dict[str, int] = {}
    for rec in recs:
        key = str(rec.get("score_source", "unknown"))
        sources[key] = sources.get(key, 0) + 1
    return {
        "count": len(recs),
        "scores": scores,
        "mean_score": sum(scores) / len(scores) if scores else None,
        "score_sources": sources,
        "signatures": [list(signature(r)) for r in recs],
    }


def compare(a: List[dict], b: List[dict]) -> dict:
    sa = {signature(r) for r in a}
    sb = {signature(r) for r in b}
    union = sa | sb
    overlap = len(sa & sb) / len(union) if union else None
    mean_a = summarize(a)["mean_score"]
    mean_b = summarize(b)["mean_score"]
    return {
        "topk_set_overlap": overlap,
        "top1_changed": bool(a and b and signature(a[0]) != signature(b[0])),
        "mean_score_delta": (mean_a - mean_b) if mean_a is not None and mean_b is not None else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Weather/occasion ablation study")
    parser.add_argument("--wardrobe", type=Path, default=None, help="SQLite wardrobe fixture")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    report = {
        "evaluation": "ablation_weather_occasion",
        "status": "PENDING",
        "date": datetime.now(timezone.utc).isoformat(),
        "wardrobe": str(args.wardrobe) if args.wardrobe else None,
        "checkpoint": str(args.checkpoint),
        "conditions": ["baseline", "winter_weather", "formal_occasion", "combined"],
        "metrics": None,
        "blockers": [],
    }
    blockers: list[str] = []
    if args.wardrobe is None or not args.wardrobe.exists():
        blockers.append(f"Wardrobe fixture not found: {args.wardrobe}")
    if not args.checkpoint.exists():
        blockers.append(f"Checkpoint not found: {args.checkpoint}")
    if blockers:
        report["blockers"] = blockers
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 2

    try:
        from backend.config import settings
        from backend.database import db
        from backend.models.compatibility import CompatibilityModel
        import backend.services.recommendation_service as rs

        results_dir = Path("evaluation/results")
        results_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        fixture = results_dir / f"ablation_fixture_{stamp}.db"
        shutil.copy2(args.wardrobe, fixture)

        settings.database_path = fixture
        settings.compatibility_checkpoint = str(args.checkpoint)
        settings.device = args.device
        db.init_db()
        items = db.get_items()
        categories = {item.get("category") for item in items}
        with_embeddings = sum(item.get("embedding") is not None for item in items)
        if not {"Tops", "Bottoms"} <= categories or with_embeddings < 2:
            report["status"] = "BLOCKED"
            report["blockers"] = [
                f"Fixture needs Tops+Bottoms and embeddings; found categories={sorted(categories)}, embeddings={with_embeddings}"
            ]
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
            return 2

        wrapper = CompatibilityModel(str(args.checkpoint), device=args.device)
        wrapper.load()
        if not wrapper.is_loaded():
            raise RuntimeError(f"Compatibility checkpoint failed to load: {wrapper.load_error}")
        rs.compatibility_model = wrapper

        runs = {
            "baseline": dict(occasion="casual"),
            "winter_weather": dict(occasion="casual", temperature=5.0, weather_condition="snow"),
            "formal_occasion": dict(occasion="formal"),
            "combined": dict(occasion="formal", temperature=5.0, weather_condition="snow"),
        }
        outputs = {}
        for name, kwargs in runs.items():
            result = rs.recommendation_service.generate(top_k=args.top_k, **kwargs)
            outputs[name] = summarize(result.get("recommendations", []))

        report["status"] = "PASSED"
        report["fixture_copy"] = str(fixture)
        report["wardrobe_items"] = len(items)
        report["items_with_embeddings"] = with_embeddings
        report["runs"] = outputs
        report["metrics"] = {
            "weather_effect": compare(
                rs.recommendation_service.generate(top_k=args.top_k, occasion="casual")["recommendations"],
                rs.recommendation_service.generate(top_k=args.top_k, occasion="casual", temperature=5.0, weather_condition="snow")["recommendations"],
            ),
            "occasion_effect": compare(
                rs.recommendation_service.generate(top_k=args.top_k, occasion="casual")["recommendations"],
                rs.recommendation_service.generate(top_k=args.top_k, occasion="formal")["recommendations"],
            ),
        }
    except Exception as exc:  # noqa: BLE001
        report["status"] = "FAILED"
        report["blockers"] = [f"Ablation error: {exc}"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASSED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
