# backend/utils/preprocessing.py
"""Image validation and preprocessing helpers."""

from pathlib import Path
from typing import Tuple

from PIL import Image

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_FILE_SIZE_MB = 8


def validate_image_file(filename: str, file_size_bytes: int) -> Tuple[bool, Optional[str]]:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported image type '{suffix}'."
    max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    if file_size_bytes > max_bytes:
        return False, f"File too large (> {MAX_FILE_SIZE_MB} MB)."
    return True, None


def load_image(image_path: str) -> Image.Image:
    return Image.open(image_path).convert("RGB")


def safe_filename(filename: str) -> str:
    return Path(filename).name  # basename only, prevents traversal


def dominant_color(image_path: str, palette_size: int = 3) -> str:
    """Return a JSON list of dominant RGB colors for an image.

    Uses PIL's median-cut quantization. Falls back to the average color if
    quantization fails. Result is a JSON string suitable for `color_metadata`.
    """
    import json

    img = load_image(image_path)
    img.thumbnail((128, 128))
    try:
        quantized = img.quantize(colors=palette_size, method=Image.Quantize.MEDIANCUT)
        palette = quantized.getpalette() or []
        counts = quantized.getcolors() or []
        counts.sort(reverse=True)
        colors: list[list[int]] = []
        for count, index in counts[:palette_size]:
            offset = index * 3
            if offset + 2 < len(palette):
                colors.append(list(palette[offset : offset + 3]))
        if colors:
            return json.dumps(colors)
    except Exception:  # noqa: BLE001
        pass
    small = img.resize((1, 1))
    return json.dumps([list(small.getpixel((0, 0)))])
