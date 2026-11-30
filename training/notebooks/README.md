# Google Colab Training Notebooks

Run in this order after downloading the Polyvore metadata and Kaggle images:

1. `01_cnn_categorizer_training.ipynb` - builds a 5-class ImageFolder dataset and trains `backend/checkpoints/categorizer.pt`.
2. `02_clip_embeddings_extraction.ipynb` - builds an item-id manifest and extracts frozen CLIP ViT-B/32 embeddings to `datasets/processed/embeddings.jsonl`.
3. `03_transformer_compatibility_training.ipynb` - validates the dataset, prepares compatibility train/val samples, and trains `backend/checkpoints/compatibility.pt`.

## Prerequisites
- Polyvore metadata in `datasets/polyvore/` (already downloaded locally).
- Kaggle images in `datasets/polyvore/images/` (requires Kaggle account/auth; not committed).
- CUDA runtime in Colab recommended. Local torch here is CPU-only.
- Do not commit `.pt` checkpoints or dataset images.

## Integrity
These notebooks contain runnable steps, not results. Metrics must be copied from the actual Colab output into `TEST_REPORT.md`; no values are pre-filled.
