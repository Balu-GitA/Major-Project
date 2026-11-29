# training/generate_demo_wardrobe.py
"""Generate a SYNTHETIC demo wardrobe of placeholder item images (Phase 1).

IMPORTANT: These are colored placeholder images created with PIL, used only
to exercise the upload -> categorize -> embed -> recommend pipeline locally.
They are NOT real clothing photographs and must be replaced with
user-provided photographs for a genuine demonstration. No dataset images are
fabricated or claimed as downloaded by this script.
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CATEGORIES = ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"]
COLORS = {
    "Tops": (70, 130, 180),
    "Bottoms": (60, 90, 60),
    "Shoes": (110, 70, 50),
    "Outerwear": (120, 90, 130),
    "Accessories": (180, 150, 60),
}
PER_CATEGORY = 8
SIZE = (224, 224)
OUTPUT_DIR = Path("backend/data/wardrobe_images")


def _font():
    try:
        return ImageFont.truetype("arial.ttf", 18)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def generate(output_dir: Path = OUTPUT_DIR, per_category: int = PER_CATEGORY) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    font = _font()
    count = 0
    for category in CATEGORIES:
        for i in range(per_category):
            img = Image.new("RGB", SIZE, COLORS[category])
            draw = ImageDraw.Draw(img)
            draw.rectangle([8, 8, SIZE[0] - 8, SIZE[1] - 8], outline=(255, 255, 255), width=3)
            draw.text((16, 90), "SYNTHETIC", fill=(255, 255, 255), font=font)
            draw.text((16, 120), category, fill=(255, 255, 255), font=font)
            draw.text((16, 150), f"item {i + 1}", fill=(255, 255, 255), font=font)
            path = output_dir / f"SYNTHETIC_{category.lower()}_{i + 1:02d}.png"
            img.save(path)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic demo wardrobe images")
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    parser.add_argument("--per-category", type=int, default=PER_CATEGORY)
    args = parser.parse_args()
    n = generate(Path(args.output), args.per_category)
    print(f"Generated {n} SYNTHETIC placeholder images in {args.output}")


if __name__ == "__main__":
    main()
