# backend/models/categorizer.py
"""CNN clothing categorizer (Phase 4).

Fine-tuned ResNet18 or MobileNetV2 for 5 wardrobe categories:
Tops, Bottoms, Shoes, Outerwear, Accessories.

IMPORTANT: An ImageNet-pretrained backbone alone is NOT used as a wardrobe
classifier. Predictions are returned only when a trained fine-tuned checkpoint
is loaded. Until a checkpoint is available, the API returns category=None and
the user can select/correct the category manually.
"""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Optional, Tuple

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


class Categorizer:
    """Wardrobe item category classifier."""

    CATEGORIES = ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"]

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: str = "cpu",
        backbone: str = "resnet18",
    ):
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device = torch.device(device)
        self.backbone_name = backbone
        self.model: Optional[nn.Module] = None
        self.loaded = False
        self.load_error: Optional[str] = None
        self.categories = list(self.CATEGORIES)
        self._lock = Lock()
        self._transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def _build_model(self, backbone: str, num_classes: int) -> nn.Module:
        if backbone == "mobilenet_v2":
            model = models.mobilenet_v2(weights=None)
            in_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(in_features, num_classes)
            return model
        # Default: resnet18
        model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    @classmethod
    def _checkpoint_categories(cls, payload: dict) -> Optional[list[str]]:
        """Resolve the class order used by a checkpoint's output logits.

        New checkpoints store ``class_to_idx``; older ones only store the
        ``categories`` list. Either way it must be a permutation of the five
        project categories so logits are decoded correctly.
        """
        mapping = payload.get("class_to_idx")
        if isinstance(mapping, dict) and mapping:
            ordered: list[Optional[str]] = [None] * len(mapping)
            for name, idx in mapping.items():
                if not isinstance(idx, int) or not 0 <= idx < len(ordered):
                    return None
                ordered[idx] = name
            if any(name is None for name in ordered):
                return None
            categories = ordered
        else:
            categories = payload.get("categories")
        if not isinstance(categories, list) or sorted(categories) != sorted(cls.CATEGORIES):
            return None
        return list(categories)

    def load(self) -> None:
        """Load a trained checkpoint. Safe to call multiple times."""
        with self._lock:
            if self.loaded or self.load_error:
                return
            if self.checkpoint_path is None or not self.checkpoint_path.exists():
                self.load_error = (
                    f"Checkpoint not found: {self.checkpoint_path}. "
                    "Train the categorizer (training/train_categorizer.py) and place "
                    "the checkpoint at the configured path."
                )
                return
            try:
                payload = torch.load(self.checkpoint_path, map_location=self.device)
                backbone = payload.get("backbone", self.backbone_name)
                categories = self._checkpoint_categories(payload)
                if categories is None:
                    self.load_error = (
                        f"Checkpoint category order could not be resolved from {self.checkpoint_path}"
                    )
                    return
                model = self._build_model(backbone, len(categories))
                state = payload.get("model_state_dict", payload)
                model.load_state_dict(state)
                model.to(self.device)
                model.eval()
                self.model = model
                self.backbone_name = backbone
                self.categories = categories
                self.loaded = True
                self.load_error = None
            except Exception as exc:  # noqa: BLE001
                self.model = None
                self.loaded = False
                self.load_error = f"Failed to load categorizer checkpoint: {exc}"

    def predict(self, image_path: str) -> Tuple[Optional[str], Optional[float]]:
        """Return (category, confidence) or (None, None) if unavailable."""
        if not self.loaded:
            self.load()
        if not self.loaded or self.model is None:
            return None, None
        try:
            image = Image.open(image_path).convert("RGB")
            tensor = self._transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1)[0]
                conf, idx = torch.max(probs, dim=0)
            return self.categories[int(idx.item())], float(conf.item())
        except Exception:  # noqa: BLE001
            return None, None

    def is_loaded(self) -> bool:
        return self.loaded

    def status(self) -> dict:
        return {
            "loaded": self.loaded,
            "backbone": self.backbone_name,
            "device": str(self.device),
            "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
            "categories": self.categories,
            "error": self.load_error,
        }


categorizer = Categorizer()
