# backend/models/categorizer.py
"""CNN clothing categorizer (Phase 4).

Placeholder stub. Real implementation: fine-tuned ResNet18/MobileNetV2
classifying items into Tops/Bottoms/Shoes/Outerwear/Accessories with confidence.
"""

from typing import Optional, Tuple


class Categorizer:
    """Wardrobe item category classifier."""

    CATEGORIES = ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"]

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cpu"):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.loaded = False

    def load(self) -> None:
        """Load trained checkpoint. No-op until Phase 4 checkpoint exists."""
        self.loaded = True

    def predict(self, image_path: str) -> Tuple[Optional[str], Optional[float]]:
        """Return (category, confidence). Not implemented until Phase 4."""
        return None, None

    def is_loaded(self) -> bool:
        return self.loaded


categorizer = Categorizer()
