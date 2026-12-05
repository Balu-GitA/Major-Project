# training/prepare_fashion_products.py
"""Prepare the ashraq/fashion-product-images dataset for this project.

The source dataset (Myntra catalog mirror) contains product images plus
attributes (gender, master/sub/article type, colour, season, usage) but **no
outfits and no compatibility labels**. This script:

1. Extracts the kept images to ``<out-root>/images/<id>.jpg``.
2. Maps article types to the project's five wardrobe categories.
3. Writes ``items.jsonl`` and a ``summary.json`` with honest counts.
4. Optionally builds an ImageFolder tree (``<out-root>/categorizer``) with
   train/val class folders using hard links so the CNN trainer can run.

The dataset is catalog data, not an outfit benchmark. Any compatibility model
trained from it must be described as weakly supervised (see
``training/build_pseudo_outfits.py``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pyarrow.parquet as pq
from PIL import Image

CATEGORIES = ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"]

# Explicit article-type -> project category mapping for this catalog.
ARTICLE_CATEGORY: Dict[str, str] = {
    # Tops
    "Tshirts": "Tops",
    "Shirts": "Tops",
    "Tops": "Tops",
    "Kurtas": "Tops",
    "Kurtis": "Tops",
    "Tunics": "Tops",
    "Sweaters": "Tops",
    "Sweatshirts": "Tops",
    "Innerwear Vests": "Tops",
    "Camisoles": "Tops",
    "Kurta Sets": "Tops",
    "Lounge Tshirts": "Tops",
    # Bottoms
    "Jeans": "Bottoms",
    "Trousers": "Bottoms",
    "Shorts": "Bottoms",
    "Track Pants": "Bottoms",
    "Leggings": "Bottoms",
    "Capris": "Bottoms",
    "Skirts": "Bottoms",
    "Patiala": "Bottoms",
    "Jeggings": "Bottoms",
    "Salwar": "Bottoms",
    "Churidar": "Bottoms",
    "Lounge Pants": "Bottoms",
    "Lounge Shorts": "Bottoms",
    "Tights": "Bottoms",
    # Shoes
    "Casual Shoes": "Shoes",
    "Sports Shoes": "Shoes",
    "Formal Shoes": "Shoes",
    "Heels": "Shoes",
    "Flats": "Shoes",
    "Sandals": "Shoes",
    "Flip Flops": "Shoes",
    "Booties": "Shoes",
    "Sports Sandals": "Shoes",
    "Boots": "Shoes",
    # Outerwear
    "Jackets": "Outerwear",
    "Blazers": "Outerwear",
    "Nehru Jackets": "Outerwear",
    "Rain Jacket": "Outerwear",
    "Shrug": "Outerwear",
    "Waistcoat": "Outerwear",
    "Trench Coat": "Outerwear",
    "Overcoat": "Outerwear",
    "Coat": "Outerwear",
    "Parka": "Outerwear",
    "Cardigan": "Outerwear",
    "Hoodie": "Outerwear",
    # Accessories
    "Watches": "Accessories",
    "Handbags": "Accessories",
    "Backpacks": "Accessories",
    "Belts": "Accessories",
    "Sunglasses": "Accessories",
    "Wallets": "Accessories",
    "Caps": "Accessories",
    "Earrings": "Accessories",
    "Pendant": "Accessories",
    "Necklace and Chains": "Accessories",
    "Ring": "Accessories",
    "Bangle": "Accessories",
    "Bracelet": "Accessories",
    "Scarves": "Accessories",
    "Stoles": "Accessories",
    "Ties": "Accessories",
    "Cufflinks": "Accessories",
    "Socks": "Accessories",
    "Gloves": "Accessories",
    "Mufflers": "Accessories",
    "Headwear": "Accessories",
    "Headband": "Accessories",
    "Dupatta": "Accessories",
    "Clutches": "Accessories",
    "Laptop Bag": "Accessories",
    "Duffel Bag": "Accessories",
    "Messenger Bag": "Accessories",
    "Mobile Pouch": "Accessories",
    "Waist Pouch": "Accessories",
    "Travel Accessory": "Accessories",
    "Umbrellas": "Accessories",
    "Wristbands": "Accessories",
    "Jewellery Set": "Accessories",
    "Accessory Gift Set": "Accessories",
    "Trolley Bag": "Accessories",
    "Rucksacks": "Accessories",
    "Tablet Sleeve": "Accessories",
    "Key chain": "Accessories",
    "Hair Accessory": "Accessories",
}

NON_FASHION_MASTER = {"Personal Care", "Free Items", "Sporting Goods", "Home"}

# One-piece garments are wearable but do not fit the five-category top/bottom
# taxonomy; skip them rather than mislabel them as a top.
SKIP_ARTICLE = {
    "Sarees",
    "Dresses",
    "Jumpsuit",
    "Rompers",
    "Lehenga Choli",
    "Clothing Set",
    "Briefs",
    "Boxers",
    "Bra",
    "Shapewear",
    "Baby Dolls",
    "Nightdress",
    "Night suits",
    "Bath Robe",
    "Robe",
    "Swimwear",
    "Shoe Accessories",
    "Shoe Laces",
    "Sports Accessories",
    "Sports Equipment",
    "Trunk",
    "Suspenders",
    "Tracksuits",
    "Stockings",
    "Salwar and Dupatta",
    "Water Bottle",
    "Free Gifts",
    "Cushion Covers",
    "Face Moisturisers",
    "Face Wash and Cleanser",
    "Sunscreen",
    "Toner",
}


def set_seed(seed: int) -> None:
    random.seed(seed)


def iter_rows(raw_root: Path, limit: int = 0) -> Iterable[dict]:
    files = sorted(Path(raw_root).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {raw_root}")
    seen = 0
    for path in files:
        table = pq.read_table(path)
        for row in table.to_pylist():
            yield row
            seen += 1
            if limit and seen >= limit:
                return


def map_item(row: dict) -> Optional[str]:
    master = str(row.get("masterCategory") or "")
    article = str(row.get("articleType") or "")
    if master in NON_FASHION_MASTER or article in SKIP_ARTICLE:
        return None
    return ARTICLE_CATEGORY.get(article)


def split_for(item_id: str, seed: int, content_key: Optional[str] = None) -> str:
    """Deterministic 80/10/10 split, independent of category.

    When ``content_key`` (image content hash) is supplied, identical images always
    land in the same split. The catalog contains byte-identical products under
    different ids; hashing only the id leaked those duplicates across splits
    (64 test images were found in train), inflating held-out accuracy.
    """
    key = content_key if content_key else item_id
    digest = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def write_image(blob: bytes, dest: Path, quality: int = 92) -> tuple[int, int]:
    with Image.open(BytesIO(blob)) as img:
        img.verify()
    with Image.open(BytesIO(blob)) as img:
        rgb = img.convert("RGB")
        dest.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dest, format="JPEG", quality=quality, optimize=False)
        return rgb.size


def link_or_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def build_imagefolder(
    items: List[dict],
    out_root: Path,
    max_per_class: int,
    seed: int,
) -> Dict[str, Dict[str, int]]:
    rng = random.Random(seed)
    by_split_cat: Dict[str, Dict[str, List[dict]]] = {
        split: defaultdict(list) for split in ("train", "val")
    }
    for item in items:
        split = item["split"]
        if split in by_split_cat:
            by_split_cat[split][item["category"]].append(item)

    counts: Dict[str, Dict[str, int]] = {}
    for split, cats in by_split_cat.items():
        counts[split] = {}
        for category in CATEGORIES:
            pool = list(cats.get(category, []))
            rng.shuffle(pool)
            if max_per_class and len(pool) > max_per_class:
                pool = pool[:max_per_class]
            counts[split][category] = len(pool)
            for item in pool:
                src = Path(item["image_path"])
                dest = out_root / split / category / f"{item['id']}.jpg"
                link_or_copy(src, dest)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare fashion product catalog")
    parser.add_argument("--raw-root", default="datasets/fashion_product/raw_384")
    parser.add_argument("--out-root", default="datasets/fashion_product")
    parser.add_argument("--limit", type=int, default=0, help="Process only N rows (smoke)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-per-class", type=int, default=5000)
    parser.add_argument("--no-imagefolder", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    image_root = out_root / "images"
    image_root.mkdir(parents=True, exist_ok=True)

    items: List[dict] = []
    skipped_article: Counter[str] = Counter()
    skipped_nonfashion = 0
    corrupt = 0
    seen_ids = set()

    for row in iter_rows(raw_root, args.limit):
        item_id = str(row.get("id"))
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        category = map_item(row)
        if category is None:
            article = str(row.get("articleType") or "?")
            if str(row.get("masterCategory") or "") in NON_FASHION_MASTER:
                skipped_nonfashion += 1
            else:
                skipped_article[article] += 1
            continue
        image = row.get("image") or {}
        blob = image.get("bytes") if isinstance(image, dict) else None
        if not blob:
            corrupt += 1
            continue
        dest = image_root / f"{item_id}.jpg"
        try:
            width, height = write_image(blob, dest)
        except Exception:  # noqa: BLE001 - unreadable image is counted, not used
            corrupt += 1
            dest.unlink(missing_ok=True)
            continue
        content_hash = hashlib.md5(blob).hexdigest()
        year = row.get("year")
        try:
            year_value = int(year) if year is not None and year == year else None
        except (TypeError, ValueError):
            year_value = None
        items.append(
            {
                "id": item_id,
                "category": category,
                "master_category": row.get("masterCategory"),
                "sub_category": row.get("subCategory"),
                "article_type": row.get("articleType"),
                "gender": row.get("gender"),
                "color": row.get("baseColour"),
                "season": row.get("season"),
                "year": year_value,
                "usage": row.get("usage"),
                "name": row.get("productDisplayName"),
                "image_path": str(dest).replace("\\", "/"),
                "image_md5": content_hash,
                "width": width,
                "height": height,
                "split": split_for(item_id, args.seed, content_hash),
            }
        )

    items.sort(key=lambda x: int(x["id"]))
    with (out_root / "items.jsonl").open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    (out_root / "available_item_ids.json").write_text(
        json.dumps([item["id"] for item in items], indent=2), encoding="utf-8"
    )

    category_counts = Counter(item["category"] for item in items)
    split_counts = Counter(item["split"] for item in items)
    gender_counts = Counter(item["gender"] for item in items)
    usage_counts = Counter(item["usage"] for item in items)
    size_counts = Counter(f"{item['width']}x{item['height']}" for item in items)

    summary = {
        "source": "https://huggingface.co/datasets/benitomartin/fashion-product-images-small-384x512",
        "original": "https://huggingface.co/datasets/ashraq/fashion-product-images-small",
        "upstream": "https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small",
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "items": len(items),
        "unique_ids": len(seen_ids),
        "corrupt_images": corrupt,
        "skipped_non_fashion": skipped_nonfashion,
        "skipped_article_types": dict(skipped_article.most_common()),
        "categories": dict(category_counts),
        "splits": dict(split_counts),
        "genders": dict(gender_counts),
        "usages": dict(usage_counts),
        "image_sizes": dict(size_counts),
        "note": "Catalog products, not outfits. No compatibility labels exist in this source.",
    }

    if not args.no_imagefolder:
        folder_counts = build_imagefolder(items, out_root / "categorizer", args.max_per_class, args.seed)
        summary["categorizer_imagefolder"] = folder_counts

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
