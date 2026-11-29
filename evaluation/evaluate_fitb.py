"""Fill-In-The-Blank (FITB) accuracy evaluation (Phase 10).

This script is a runnable placeholder. It does NOT fabricate metrics.
It verifies required inputs exist and writes a PENDING status report.
Run real evaluation only after Polyvore dataset + trained compatibility checkpoint are available.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="FITB evaluation (Phase 10, pending until data+checkpoint available)")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to Polyvore dataset root")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained compatibility checkpoint")
    parser.add_argument("--split", default="test", help="Dataset split (default: test)")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path")
    args = parser.parse_args()

    blockers = []
    if not args.dataset.exists():
        blockers.append(f"Dataset not found: {args.dataset}")
    required = args.dataset / "fill_in_blank_test.json"
    alt = args.dataset / "fill_in_the_blank_test.json"
    if args.dataset.exists() and not required.exists() and not alt.exists():
        blockers.append(f"FITB file not found: {required} (or {alt})")
    if not args.checkpoint.exists():
        blockers.append(f"Checkpoint not found: {args.checkpoint}")

    report = {
        "evaluation": "FITB",
        "status": "PENDING" if blockers else "READY_BUT_NOT_EXECUTED",
        "date": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.dataset),
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "metrics": None,
        "blockers": blockers,
        "note": "No fabricated metrics. Implement/run full FITB scoring after dataset and trained checkpoint are available.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if blockers:
        print("FITB evaluation PENDING due to blockers.")
        return 2
    print("Inputs found, but full FITB scoring is not implemented in this workspace build.")
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
