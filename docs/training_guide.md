# Training Guide

## Important
- Training is offline (Colab/local GPU). **Never train during API requests**.
- No fabricated metrics. Record actual outputs only.

## Environment
```powershell
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
```
For GPU training, use a CUDA-enabled PyTorch build in Colab/local.

## 1. Dataset (Polyvore)
See `docs/dataset.md`. Metadata is downloaded locally; images are external/user-performed. Expected metadata files:
- `train_no_dup.json`, `valid_no_dup.json`, `test_no_dup.json`
- `fill_in_blank_test.json` (loader also accepts README name `fill_in_the_blank_test.json`)
- `fashion_compatibility_prediction.txt` (loader also accepts README name `fashion-compatibility-prediction.txt`)
- `category_id.txt`
- images (Kaggle archive) under `datasets/polyvore/images/`

Validate metadata (and images if present):
```powershell
.\.venv\Scripts\python.exe -m training.validate_dataset --root datasets/polyvore
.\.venv\Scripts\python.exe -m training.validate_dataset --root datasets/polyvore --require-images --strict
```

Preprocess (run as a module so package imports resolve):
```powershell
.\.venv\Scripts\python.exe -m training.preprocess --root datasets/polyvore --output datasets/processed
```
This writes `compatibility_train.jsonl` and `compatibility_val.jsonl` with category maps.

## 2. CNN Categorizer (ResNet18/MobileNetV2)
Data layout:
```text
data-root/
  train/Tops ... Bottoms ... Shoes ... Outerwear ... Accessories
  val/Tops ...
```
Train:
```powershell
.\.venv\Scripts\python.exe training/train_categorizer.py --data-root <data-root> --backbone resnet18 --output backend/checkpoints/categorizer.pt
```
Checkpoint includes `model_state_dict`, `backbone`, `categories`, `best_val_acc`, `history`.

## 3. CLIP Embeddings (frozen ViT-B/32)
```powershell
.\.venv\Scripts\python.exe training/extract_embeddings.py --images <image-dir> --output datasets/processed/embeddings.jsonl
```
Runtime backend also computes/stores embeddings on upload.

## 4. Transformer Compatibility Model
Architecture: input projection + category embeddings + Transformer encoder (self-attn, mask) + learnable cross-attention query + MLP + sigmoid.
Train:
```powershell
.\.venv\Scripts\python.exe training/train_compatibility.py --train datasets/processed/compatibility_train.jsonl --val datasets/processed/compatibility_val.jsonl --embeddings datasets/processed/embeddings.jsonl --output backend/checkpoints/compatibility.pt
```

## 5. Load checkpoints
Place in:
- `backend/checkpoints/categorizer.pt`
- `backend/checkpoints/compatibility.pt`

Restart backend. Check `/health` for `models.*.loaded`.

## 6. Reproducibility
- Set seeds in training scripts (`--seed`).
- Record dataset split, hyperparams, checkpoint hash, and actual metrics in `TEST_REPORT.md`.