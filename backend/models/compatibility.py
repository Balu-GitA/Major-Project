# backend/models/compatibility.py
"""Transformer compatibility model (Phase 6).

Placeholder stub. Real implementation: CLIP item embeddings + category
embeddings + Transformer encoder + learnable cross-attention query + MLP
head -> sigmoid compatibility score. Loaded once at startup for inference.
"""

from typing import List, Optional
from pathlib import Path

import numpy as np


class CompatibilityModel:
    """Outfit compatibility scorer."""

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cpu"):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.loaded = False

    def load(self) -> None:
        """Load trained checkpoint. No-op until Phase 6."""
        self.loaded = True

    def score_outfit(self, item_embeddings: List[np.ndarray], categories: Optional[List[str]] = None) -> Optional[float]:
        """Return compatibility score in [0, 1]. Not implemented until Phase 6."""
        return None

    def is_loaded(self) -> bool:
        return self.loaded


compatibility_model = CompatibilityModel()
