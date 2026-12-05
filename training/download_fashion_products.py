# training/download_fashion_products.py
"""Resumable downloader for the fashion-product catalog parquet shards.

The HuggingFace CDN occasionally drops long connections. This script downloads
each shard to a ``.part`` file, resumes with HTTP Range, retries, and verifies
the final byte size against the Hub metadata before renaming.

Usage:
    python training/download_fashion_products.py
    python training/download_fashion_products.py --out-root datasets/fashion_product/raw_384
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import requests

REPO = "benitomartin/fashion-product-images-small-384x512"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/data"
SHARDS = {
    "train-00000-of-00005.parquet": 406357533,
    "train-00001-of-00005.parquet": 405499523,
    "train-00002-of-00005.parquet": 404480368,
    "train-00003-of-00005.parquet": 409099398,
    "train-00004-of-00005.parquet": 405484036,
}
CHUNK = 1024 * 1024


def download(url: str, dest: Path, expected: int, attempts: int = 12) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and dest.stat().st_size == expected:
        print(f"ok {dest.name} ({expected} bytes)", flush=True)
        return
    # Reuse the largest partial file (a previous downloader may have written to
    # either the destination or the .part name).
    candidates = [p for p in (part, dest) if p.exists()]
    if candidates:
        best = max(candidates, key=lambda p: p.stat().st_size)
        if best != part:
            part.unlink(missing_ok=True)
            best.replace(part)
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        if dest.exists() and dest.stat().st_size == expected:
            print(f"ok {dest.name} ({expected} bytes)")
            return
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 416 and have == expected:
                    part.replace(dest)
                    print(f"ok {dest.name} ({expected} bytes)")
                    return
                if r.status_code == 200 and have:
                    # Server ignored Range; restart cleanly.
                    have = 0
                    part.unlink(missing_ok=True)
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                if mode == "wb" and part.exists():
                    part.unlink()
                with part.open(mode) as f:
                    for chunk in r.iter_content(CHUNK):
                        if chunk:
                            f.write(chunk)
            got = part.stat().st_size if part.exists() else 0
            if got == expected:
                part.replace(dest)
                print(f"ok {dest.name} ({expected} bytes)")
                return
            print(f"incomplete {dest.name}: {got}/{expected} (attempt {attempt})")
        except Exception as exc:  # noqa: BLE001 - retry any network failure
            print(f"retry {dest.name} attempt {attempt}: {exc}")
        time.sleep(min(5 * attempt, 30))
    raise RuntimeError(f"Failed to download {dest.name} after {attempts} attempts")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download fashion-product parquet shards")
    parser.add_argument("--out-root", default="datasets/fashion_product/raw_384")
    args = parser.parse_args()

    out = Path(args.out_root)
    out.mkdir(parents=True, exist_ok=True)
    for name, expected in SHARDS.items():
        download(f"{BASE}/{name}", out / name, expected)
    total = sum(p.stat().st_size for p in out.glob("*.parquet"))
    print(f"done: {total} bytes in {out}")


if __name__ == "__main__":
    main()
