# backend/models/embedder.py
"""CLIP image embedder (Phase 5).

Frozen CLIP ViT-B/32 produces a normalized 512-dim embedding per wardrobe
item. The model is loaded once and cached; CPU and CUDA are supported.

Embeddings are stored in SQLite as float32 BLOBs and used for compatibility
scoring (Phase 6/7).
"""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Optional

import numpy as np
import torch
from PIL import Image


class Embedder:
    """CLIP-based image feature extractor."""

    EMBEDDING_DIM = 512

    def __init__(self, model_name: str = "ViT-B/32", device: str = "cpu"):
        self.model_name = model_name
        self.device = torch.device(device)
        self.model = None
        self.preprocess = None
        self.loaded = False
        self.load_error: Optional[str] = None
        self._lock = Lock()

    def load(self) -> None:
        """Load the frozen CLIP model once."""
        with self._lock:
            if self.loaded or self.load_error:
                return
            try:
                import clip  # type: ignore

                model, preprocess = clip.load(self.model_name, device=self.device, jit=False)
                model.eval()
                for p in model.parameters():
                    p.requires_grad = False
                self.model = model
                self.preprocess = preprocess
                self.loaded = True
                self.load_error = None
            except Exception as exc:  # noqa: BLE001
                self.model = None
                self.preprocess = None
                self.loaded = False
                self.load_error = f"Failed to load CLIP {self.model_name}: {exc}"

    def embed(self, image_path: str) -> Optional[np.ndarray]:
        """Return an L2-normalized 512-dim embedding, or None if unavailable."""
        if not self.loaded:
            self.load()
        if not self.loaded or self.model is None or self.preprocess is None:
            return None
        try:
            image = Image.open(image_path).convert("RGB")
            tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                features = self.model.encode_image(tensor)
                features = features / features.norm(dim=-1, keepdim=True)
            vec = features[0].detach().cpu().numpy().astype(np.float32)
            if vec.shape != (self.EMBEDDING_DIM,):
                return None
            return vec
        except Exception:  # noqa: BLE001
            return None

    def is_loaded(self) -> bool:
        return self.loaded

    def status(self) -> dict:
        return {
            "loaded": self.loaded,
            "model_name": self.model_name,
            "device": str(self.device),
            "embedding_dim": self.EMBEDDING_DIM,
            "error": self.load_error,
        }


embedder = Embedder()
