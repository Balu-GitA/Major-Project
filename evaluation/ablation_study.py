"""Ablation study: weather/occasion conditioning (Phase 10).

Runnable placeholder - does NOT fabricate metrics.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Ablation study (Phase 10, pending until runnable evaluation setup exists)")
    parser.add_argument("--wardrobe", type=Path, default=None, help="Optional wardrobe DB/fixture path")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path")
    args = parser.parse_args()

    blockers = []
    if args.wardrobe is not None and not args.wardrobe.exists():
        blockers.append(f"Wardrobe fixture not found: {args.wardrobe}")
    if args.wardrobe is None:
        blockers.append("No wardrobe fixture/DB provided for reproducible ablation run.")

    report = {
        "evaluation": "ablation_weather_occasion",
        "status": "PENDING" if blockers else "READY_BUT_NOT_EXECUTED",
        "date": datetime.now(timezone.utc).isoformat(),
        "wardrobe": str(args.wardrobe) if args.wardrobe else None,
        "conditions": ["with_weather_occasion", "without_weather_occasion"],
        "metrics": None,
        "blockers": blockers,
        "note": "No fabricated metrics. Run with a fixed wardrobe fixture and record actual recommendation/score differences.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if blockers:
        print("Ablation study PENDING due to blockers.")
        return 2
    print("Input found, but full ablation measurement is not implemented in this workspace build.")
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
