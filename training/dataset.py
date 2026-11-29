# training/dataset.py
"""Polyvore Outfits dataset loader (Phase 1).

Placeholder. Real implementation downloads/loads the Polyvore dataset,
verifies usage permissions, and exposes train/val/test splits.
"""

from typing import List, Dict


class PolyvoreDataset:
    def __init__(self, root: str):
        self.root = root

    def load(self) -> List[Dict]:
        raise NotImplementedError("Polyvore dataset loading not implemented (Phase 1).")
