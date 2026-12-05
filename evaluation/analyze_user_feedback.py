"""Analyze genuine user feedback from CSV and/or SQLite feedback table (Phase C).

Never fabricates ratings: if no genuine ratings exist, reports status=PENDING.

Usage:
    python evaluation/analyze_user_feedback.py \
        --csv evaluation/results/user_feedback_collected.csv \
        --db backend/data/wardrobe.db \
        --output evaluation/results/qualitative.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List


RATING_FIELDS = [
    "compatibility_rating",
    "weather_rating",
    "occasion_rating",
    "overall_rating",
]


def _summarize_numbers(values: List[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "median": None, "stddev": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "stddev": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def _read_csv_rows(csv_path: Path) -> List[dict]:
    if not csv_path.exists():
        return []
    rows: List[dict] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if not any((v or "").strip() for v in row.values()):
                continue
            rows.append(row)
    return rows


def _read_db_feedback(db_path: Path) -> List[dict]:
    if not db_path.exists():
        return []
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "feedback" not in tables:
            return []
        return [dict(r) for r in conn.execute("SELECT * FROM feedback").fetchall()]
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze user feedback CSV and SQLite table")
    parser.add_argument("--csv", type=Path, default=Path("evaluation/templates/user_feedback_template.csv"))
    parser.add_argument("--db", type=Path, default=Path("backend/data/wardrobe.db"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/results/qualitative.json"))
    args = parser.parse_args()

    csv_rows = _read_csv_rows(args.csv)
    db_rows = _read_db_feedback(args.db)

    rating_stats: Dict[str, dict] = {}
    for field in RATING_FIELDS:
        vals: List[float] = []
        for row in csv_rows:
            raw = (row.get(field) or "").strip()
            if raw:
                val = float(raw)
                if 1.0 <= val <= 5.0:
                    vals.append(val)
        rating_stats[field] = _summarize_numbers(vals)

    would_wear_yes = sum(
        1 for r in csv_rows if (r.get("would_wear") or "").strip().lower() in {"yes", "true", "1", "y"}
    )
    would_wear_total = sum(
        1 for r in csv_rows if (r.get("would_wear") or "").strip() != ""
    )

    by_occasion: Dict[str, List[float]] = {}
    for row in csv_rows:
        occ = (row.get("occasion") or "Unspecified").strip() or "Unspecified"
        raw = (row.get("overall_rating") or "").strip()
        if raw:
            val = float(raw)
            if 1.0 <= val <= 5.0:
                by_occasion.setdefault(occ, []).append(val)

    db_ratings = [float(r["rating"]) for r in db_rows if r.get("rating") is not None]
    has_data = bool(csv_rows or db_rows)

    report = {
        "evaluation": "qualitative_user_feedback",
        "status": "PASSED" if has_data else "PENDING",
        "date": datetime.now(timezone.utc).isoformat(),
        "csv_source": str(args.csv),
        "db_source": str(args.db),
        "csv_responses": len(csv_rows),
        "db_feedback_rows": len(db_rows),
        "csv_ratings": rating_stats,
        "would_wear_rate": round(would_wear_yes / would_wear_total, 4) if would_wear_total else None,
        "overall_by_occasion": {k: _summarize_numbers(v) for k, v in sorted(by_occasion.items())},
        "db_feedback_summary": _summarize_numbers(db_ratings),
        "blockers": [] if has_data else ["No genuine user feedback rows collected yet."],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
