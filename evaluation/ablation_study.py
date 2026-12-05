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
import base64
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def signature(rec: dict) -> tuple:
    return tuple(int(item["item_id"]) for item in rec.get("items", []))


def _extract_score_source(rec: dict) -> str:
    if rec.get("score_source"):
        return str(rec["score_source"])
    expl = str(rec.get("explanation", ""))
    if "Scoring:" in expl:
        return expl.split("Scoring:", 1)[1].strip().split()[0]
    return "unknown"


def summarize(recs: List[dict]) -> dict:
    scores = [float(r.get("compatibility_score", 0.0)) for r in recs]
    sources: Dict[str, int] = {}
    for rec in recs:
        key = _extract_score_source(rec)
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


def _build_catalog_fixture(
    fixture_path: Path,
    items_path: Path = Path("datasets/fashion_product/items.jsonl"),
    embeddings_path: Path = Path("datasets/processed/embeddings.jsonl"),
) -> None:
    """Populate a deterministic held-out test wardrobe DB from catalog items + CLIP embeddings."""
    import numpy as np
    from backend.config import settings
    from backend.database import db

    quotas = {"Tops": 5, "Bottoms": 4, "Shoes": 4, "Outerwear": 3, "Accessories": 4}
    selected: Dict[str, List[dict]] = {cat: [] for cat in quotas}
    with items_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("split") != "test":
                continue
            cat = row.get("category")
            if cat in quotas and len(selected[cat]) < quotas[cat]:
                selected[cat].append(row)
            if all(len(selected[c]) >= quotas[c] for c in quotas):
                break

    wanted_ids = {str(r["id"]) for rows in selected.values() for r in rows}
    emb_map: Dict[str, np.ndarray] = {}
    with embeddings_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            iid = str(row["id"])
            if iid in wanted_ids:
                if "embedding_b64" in row:
                    emb_map[iid] = np.frombuffer(base64.b64decode(row["embedding_b64"]), dtype=np.float32).copy()
                else:
                    emb_map[iid] = np.asarray(row["embedding"], dtype=np.float32)
            if len(emb_map) == len(wanted_ids):
                break

    season_cycle = ["summer", "winter", "all-season"]
    formality_cycle = ["casual", "formal", "party"]

    settings.database_path = fixture_path
    db.init_db()
    for cat, rows in selected.items():
        for idx, row in enumerate(rows):
            iid = str(row["id"])
            raw_season = (row.get("season") or "").lower()
            if "winter" in raw_season or "fall" in raw_season:
                season_tag = "winter"
            elif "summer" in raw_season or "spring" in raw_season:
                season_tag = "summer"
            else:
                season_tag = season_cycle[idx % len(season_cycle)]
            # Ensure both summer and winter options exist per category
            if idx == 0:
                season_tag = "summer"
            elif idx == 1:
                season_tag = "winter"

            raw_usage = (row.get("usage") or "").lower()
            if "formal" in raw_usage:
                formality_tag = "formal"
            elif "party" in raw_usage:
                formality_tag = "party"
            else:
                formality_tag = formality_cycle[idx % len(formality_cycle)]

            db.add_item(
                image_path=row["image_path"],
                category=cat,
                confidence=0.99,
                color_metadata=row.get("color"),
                formality_tag=formality_tag,
                season_tag=season_tag,
                embedding=emb_map.get(iid),
                image_hash=row.get("image_md5"),
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Weather/occasion ablation study")
    parser.add_argument("--wardrobe", type=Path, default=None, help="SQLite wardrobe fixture")
    parser.add_argument("--from-catalog", action="store_true", help="Build a deterministic held-out fixture from catalog test split")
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
    if args.from_catalog:
        if not Path("datasets/fashion_product/items.jsonl").exists():
            blockers.append("Catalog items.jsonl not found for --from-catalog")
        if not Path("datasets/processed/embeddings.jsonl").exists():
            blockers.append("Catalog embeddings.jsonl not found for --from-catalog")
        report["wardrobe"] = "catalog_test_fixture_20"
    elif args.wardrobe is None or not args.wardrobe.exists():
        blockers.append(f"Wardrobe fixture not found: {args.wardrobe}")
    if not args.checkpoint.exists():
        blockers.append(f"Checkpoint not found: {args.checkpoint}")
    if blockers:
        report["blockers"] = blockers
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 2

    fixture = None
    try:
        from backend.config import settings
        from backend.database import db
        from backend.models.compatibility import CompatibilityModel
        import backend.services.recommendation_service as rs

        results_dir = Path("evaluation/results")
        results_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        fixture = results_dir / f"ablation_fixture_{stamp}.db"
        if args.from_catalog:
            _build_catalog_fixture(fixture)
        else:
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
            "baseline": dict(occasion="Casual", temperature=24.0, weather_condition="clear"),
            "winter_weather": dict(occasion="Casual", temperature=5.0, weather_condition="snow"),
            "formal_occasion": dict(occasion="Formal", temperature=24.0, weather_condition="clear"),
            "combined": dict(occasion="Formal", temperature=5.0, weather_condition="snow"),
        }
        raw_outputs = {}
        outputs = {}
        for name, kwargs in runs.items():
            result = rs.recommendation_service.generate(top_k=args.top_k, **kwargs)
            recs = result.get("recommendations", [])
            raw_outputs[name] = recs
            outputs[name] = summarize(recs)

        report["status"] = "PASSED"
        report["wardrobe_items"] = len(items)
        report["items_with_embeddings"] = with_embeddings
        report["runs"] = outputs
        report["metrics"] = {
            "weather_effect": compare(raw_outputs["baseline"], raw_outputs["winter_weather"]),
            "occasion_effect": compare(raw_outputs["baseline"], raw_outputs["formal_occasion"]),
            "combined_effect": compare(raw_outputs["baseline"], raw_outputs["combined"]),
        }
    except Exception as exc:  # noqa: BLE001
        report["status"] = "FAILED"
        report["blockers"] = [f"Ablation error: {exc}"]
    finally:
        if fixture is not None and fixture.exists():
            try:
                fixture.unlink()
            except OSError:
                pass

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASSED" else 2


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
