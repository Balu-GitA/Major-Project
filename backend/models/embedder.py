# backend/models/embedder.py
"""CLIP image embedder (Phase 5).

Placeholder stub. Real implementation: frozen CLIP ViT-B/32 producing a
normalized 512-dim embedding per wardrobe item, loaded once at startup.
"""

from typing import Optional
from pathlib import Path

import numpy as np


class Embedder:
    """CLIP-based image feature extractor."""

    def __init__(self, model_name: str = "ViT-B/32", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.loaded = False

    def load(self) -> None:
        """Load CLIP model. No-op until Phase 5."""
        self.loaded = True

    def embed(self, image_path: str) -> Optional[np.ndarray]:
        """Return normalized 512-dim embedding. Not implemented until Phase 5."""
        return None

    def is_loaded(self) -> bool:
        return self.loaded


embedder = Embedder()
