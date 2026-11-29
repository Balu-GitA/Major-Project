# Training Guide

Model training is performed offline (target: Google Colab when local GPU is unavailable). Trained checkpoints are then loaded into the FastAPI backend for inference. Models are never trained during API requests.

## 1. CNN Categorizer (`training/train_categorizer.py`)
- Fine-tune ResNet18 or MobileNetV2 on labeled fashion data.
- 5 classes: Tops, Bottoms, Shoes, Outerwear, Accessories.
- Save best checkpoint to `backend/checkpoints/categorizer.pt`.

## 2. CLIP Embeddings (`training/extract_embeddings.py`)
- Load frozen CLIP ViT-B/32.
- Extract + L2-normalize 512-dim embeddings for all wardrobe/dataset items.
- Store as BLOB in SQLite.

## 3. Transformer Compatibility (`training/train_compatibility.py`)
- Train on Polyvore positive/negative outfit samples.
- Architecture: item projection + category embeddings + Transformer encoder + learnable cross-attention query + MLP head + sigmoid.
- Loss: Binary Cross-Entropy (or focal).
- Save best checkpoint to `backend/checkpoints/compatibility.pt`.

## Google Colab
Use `training/notebooks/` for offline training when local GPU is insufficient. Download trained `.pt` checkpoints and place them in `backend/checkpoints/`.

## Reproducibility
Set random seeds (Python, NumPy, PyTorch, CUDA) before each training run.
