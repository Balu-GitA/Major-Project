# backend/models/compatibility.py
"""Transformer compatibility model (Phase 6).

Architecture (per PROJECT_PLAN.md):
- CLIP item embeddings (512-dim) projected to d_model
- Learnable category embeddings added to item projections
- Transformer encoder (multi-head self-attention) over variable-length outfits
- Learnable cross-attention query attends over encoded items -> outfit vector
- MLP head + sigmoid -> compatibility score in [0, 1]

This file defines the model for both training and inference. Inference loads a
trained checkpoint; no model is trained during API requests. If no checkpoint
is present, scoring returns None (no fabricated score).
"""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch import nn


CATEGORIES = ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories", "Other"]
CATEGORY_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}


class OutfitCompatibilityModel(nn.Module):
    """Transformer + learnable cross-attention outfit compatibility scorer."""

    def __init__(
        self,
        input_dim: int = 512,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        num_categories: int = len(CATEGORIES),
        pooling: str = "cross",
        category_scale: float = 1.0,
        category_init_std: float = 1.0,
        gate_init: float = 0.0,
    ):
        super().__init__()
        if pooling not in {"cross", "mean_std", "mean_std_gated_cross"}:
            raise ValueError(f"Unknown pooling mode: {pooling}")
        self.pooling = pooling
        self.category_scale = category_scale
        self.input_proj = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model) if pooling != "cross" else None
        self.category_emb = nn.Embedding(num_categories, d_model)
        if category_init_std != 1.0:
            # A full N(0, 1) category embedding has norm ~sqrt(d_model) and can
            # overwhelm the projected CLIP signal; the improved architecture
            # uses a small initialization instead.
            nn.init.normal_(self.category_emb.weight, std=category_init_std)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.outfit_query = nn.Parameter(torch.randn(1, 1, d_model))
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        head_dim = d_model
        if pooling in {"mean_std", "mean_std_gated_cross"}:
            head_dim = 2 * d_model
        if pooling == "mean_std_gated_cross":
            head_dim += d_model
        self.gate = (
            nn.Parameter(torch.tensor(float(gate_init)))
            if pooling == "mean_std_gated_cross"
            else None
        )
        self.head = nn.Sequential(
            nn.Linear(head_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        item_embeddings: torch.Tensor,  # (B, N, input_dim)
        category_ids: torch.Tensor,  # (B, N)
        mask: Optional[torch.Tensor] = None,  # (B, N) True for padding
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.zeros(item_embeddings.shape[:2], dtype=torch.bool, device=item_embeddings.device)
        x = self.input_proj(item_embeddings)
        if self.input_norm is not None:
            x = self.input_norm(x)
        x = x + self.category_emb(category_ids) * self.category_scale
        x = self.encoder(x, src_key_padding_mask=mask)
        bsz = x.size(0)

        if self.pooling == "cross":
            q = self.outfit_query.expand(bsz, -1, -1)
            attn_out, _ = self.cross_attn(q, x, x, key_padding_mask=mask, need_weights=False)
            pooled = self.norm(attn_out.squeeze(1))
        else:
            valid = (~mask).float().unsqueeze(-1)
            mean = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
            variance = (((x - mean.unsqueeze(1)) ** 2) * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
            std = (variance + 1e-6).sqrt()
            parts = [mean, std]
            if self.pooling == "mean_std_gated_cross":
                q = self.outfit_query.expand(bsz, -1, -1)
                attn_out, _ = self.cross_attn(q, x, x, key_padding_mask=mask, need_weights=False)
                cross = self.norm(attn_out.squeeze(1))
                parts.append(self.gate * cross)
            pooled = torch.cat(parts, dim=-1)

        logits = self.head(pooled).squeeze(-1)
        return torch.sigmoid(logits)


class CompatibilityModel:
    """Inference wrapper for the trained compatibility checkpoint."""

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cpu"):
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device = torch.device(device)
        self.model: Optional[OutfitCompatibilityModel] = None
        self.loaded = False
        self.load_error: Optional[str] = None
        self._lock = Lock()

    def load(self) -> None:
        with self._lock:
            if self.loaded or self.load_error:
                return
            if self.checkpoint_path is None or not self.checkpoint_path.exists():
                self.load_error = (
                    f"Checkpoint not found: {self.checkpoint_path}. "
                    "Train the compatibility model (training/train_compatibility.py)."
                )
                return
            try:
                payload = torch.load(self.checkpoint_path, map_location=self.device)
                cfg = payload.get("config", {})
                model = OutfitCompatibilityModel(
                    input_dim=cfg.get("input_dim", 512),
                    d_model=cfg.get("d_model", 256),
                    nhead=cfg.get("nhead", 8),
                    num_layers=cfg.get("num_layers", 2),
                    dim_feedforward=cfg.get("dim_feedforward", 512),
                    dropout=cfg.get("dropout", 0.1),
                    pooling=cfg.get("pooling", "cross"),
                    category_scale=cfg.get("category_scale", 1.0),
                    category_init_std=cfg.get("category_init_std", 1.0),
                    gate_init=cfg.get("gate_init", 0.0),
                )
                state = payload.get("model_state_dict", payload)
                model.load_state_dict(state)
                model.to(self.device)
                model.eval()
                self.model = model
                self.loaded = True
                self.load_error = None
            except Exception as exc:  # noqa: BLE001
                self.model = None
                self.loaded = False
                self.load_error = f"Failed to load compatibility checkpoint: {exc}"

    def score_outfit(
        self,
        item_embeddings: Sequence[np.ndarray],
        categories: Optional[Sequence[str]] = None,
    ) -> Optional[float]:
        """Return compatibility score in [0, 1], or None if unavailable."""
        if not self.loaded:
            self.load()
        if not self.loaded or self.model is None:
            return None
        if item_embeddings is None or len(item_embeddings) == 0:
            return None
        try:
            emb = torch.tensor(np.stack(item_embeddings), dtype=torch.float32).unsqueeze(0).to(self.device)
            cats = categories or ["Other"] * len(item_embeddings)
            cat_ids = torch.tensor(
                [[CATEGORY_TO_IDX.get(c, CATEGORY_TO_IDX["Other"]) for c in cats]],
                dtype=torch.long,
                device=self.device,
            )
            mask = torch.zeros((1, emb.size(1)), dtype=torch.bool, device=self.device)
            with torch.no_grad():
                score = self.model(emb, cat_ids, mask=mask)
            return float(score.item())
        except Exception:  # noqa: BLE001
            return None

    def is_loaded(self) -> bool:
        return self.loaded

    def status(self) -> dict:
        return {
            "loaded": self.loaded,
            "device": str(self.device),
            "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
            "error": self.load_error,
        }


compatibility_model = CompatibilityModel()
