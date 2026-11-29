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
