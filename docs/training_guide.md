# Training Guide

## Important
- Training is offline (local GPU or Colab). **Never train during API requests**.
- No fabricated metrics. Record actual outputs only.
- The previously used Re-PolyVore image mirror was removed at the user's request (too large). The replacement is the **fashion-product catalog** (see `docs/dataset.md`); Polyvore metadata remains for future FITB/CP evaluation but has no images. Do not report metrics for data that was not actually run. Items without a matching image/embedding are skipped and counted in evaluation, never invented.
- The catalog has **no outfit labels**. Compatibility training on it is **weakly supervised** from rule-generated pseudo-outfits. Label such metrics `PSEUDO_OUTFIT_WEAK_SUPERVISION`; never call them Polyvore FITB/CP-AUC results.

## Environments

| Environment | Purpose |
|---|---|
| `.venv` | Existing CPU environment for the app and automated tests. Left unchanged. |
| `.venv-gpu` | CUDA-enabled PyTorch for offline training, embedding extraction, and evaluation. |

Setup GPU environment (Python 3.15 + cu126 wheels):
```powershell
.\scripts\training\00_check_disk.ps1
.\scripts\training\01_setup_gpu_env.ps1
.\scripts\training\02_verify_gpu.ps1
```

`01_setup_gpu_env.ps1` installs `torch` and `torchvision` from the official
cu126 index, then `backend/requirements.txt`, `web_app/requirements.txt`, and
OpenAI CLIP from GitHub. `torchaudio` is intentionally omitted because no
cp315 Windows wheel is published on that index.

Manual equivalent:
```powershell
py -3.15 -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install --upgrade pip
.\.venv-gpu\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision
.\.venv-gpu\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv-gpu\Scripts\python.exe -m pip install -r web_app\requirements.txt
.\.venv-gpu\Scripts\python.exe -m pip install git+https://github.com/openai/CLIP.git
.\.venv-gpu\Scripts\python.exe training\verify_gpu.py
```

## 1. Dataset

### Fashion-product catalog (current replacement)

Download the 384x512 derivative (~2.0 GB, resumable):
```powershell
.\.venv\Scripts\python.exe -m training.download_fashion_products
```

Prepare images, metadata, ImageFolder tree and pseudo-outfits:
```powershell
.\scripts\training\03_prepare_fashion_products.ps1
```

This writes:
- `datasets/fashion_product/images/<id>.jpg` - real catalog images
- `datasets/fashion_product/items.jsonl` and `summary.json`
- `datasets/fashion_product/categorizer/{train,val}/<Category>/`
- `datasets/processed/compatibility_{train,val,test}.jsonl`
- `datasets/processed/available_item_ids.json`

Splits are assigned from the **image content hash**, so byte-identical products
cannot appear in both train and test. To repair an older catalog that was split
by item id (and had duplicate images crossing splits), run the in-place regroup
and then rebuild pseudo-outfits:
```powershell
.\.venv\Scripts\python.exe training\regroup_splits_by_image.py          # dry run + audit
.\.venv\Scripts\python.exe training\regroup_splits_by_image.py --apply  # rewrite + rebuild tree
.\.venv\Scripts\python.exe training\build_pseudo_outfits.py
```
The audit is written to `datasets/fashion_product/split_dedupe_audit.json`; the
`groups_spanning_splits` field must be 0.

End-to-end catalog pipeline (prepare -> train -> embed -> weak-supervision eval):
```powershell
.\scripts\training\run_fashion_products.ps1
```

### Polyvore metadata (future FITB/CP only; images absent)

Metadata/splits: `datasets/polyvore/` (gitignored). Official images are not
downloaded. Validate metadata plus image availability once images are in place:
```powershell
.\scripts\training\04_validate_dataset.ps1 -Images <image-root>
```
For strict mode (missing images become errors):
```powershell
.\scripts\training\04_validate_dataset.ps1 -Images <image-root> -Strict
```

Preprocess Polyvore metadata (compatibility samples and available-image id lists):
```powershell
.\scripts\training\05_preprocess.ps1 -Images <image-root>
```
Writes `compatibility_train.jsonl`, `compatibility_val.jsonl`,
`available_item_ids.json`, and `missing_item_ids.json` under
`datasets/processed/`.

## 2. CNN Categorizer (ResNet18 / MobileNetV2)

The trainer consumes an ImageFolder root with `train/` and `val/` subfolders,
each containing one folder per category (Tops, Bottoms, Shoes, Outerwear,
Accessories). `03_prepare_fashion_products.ps1` builds that tree from the
catalog. Train with 4 GB VRAM defaults (AMP + gradient accumulation + batch 8):
```powershell
.\scripts\training\06_train_categorizer.ps1 -DataRoot datasets\fashion_product\categorizer -Epochs 10 -Backbone resnet18
```
Resume after interruption (uses `.latest.pt` by default):
```powershell
.\scripts\training\06_train_categorizer.ps1 -DataRoot <imagefolder-root> -Resume backend\checkpoints\categorizer.latest.pt
```
Checkpoint includes `model_state_dict`, `backbone`, `categories`,
`class_to_idx`, `best_val_acc`, `history`, hyperparams, and recovery state in
the latest file. The trainer remaps ImageFolder's alphabetical class indices to
the canonical deployment order and the backend decodes using `class_to_idx`, so
a checkpoint trained before 2026-12-05 (no `class_to_idx`) must be retrained.

## 3. CLIP Embeddings (frozen ViT-B/32)

```powershell
.\scripts\training\07_extract_embeddings.ps1 -Images <image-root> -BatchSize 8
```
Extraction is filtered to `datasets/processed/available_item_ids.json`,
supports `--resume`, and writes base64 float32 vectors to
`datasets/processed/embeddings.jsonl`. On CUDA, CLIP runs in fp16; on CPU,
float32. A failed batch is retried one image at a time.

Runtime backend also computes/stores embeddings on upload.

## 4. Transformer Compatibility Model

Architecture: input projection + LayerNorm + scaled category embeddings +
Transformer encoder (self-attention with padding mask) + **masked mean+std
pooling concatenated with a gated cross-attention vector** + MLP + sigmoid.

The default `pooling=mean_std_gated_cross` exists because the original
cross-attention-only head collapsed to a constant score on this weak-supervision
data (see `DECISIONS.md`). The gate starts at 0, so cross-attention is learned
only if it helps; mean+std carries the outfit-level signal. `pooling=cross`
remains available for the legacy architecture.

Train with 4 GB VRAM defaults:
```powershell
.\scripts\training\08_train_compatibility.ps1 -Epochs 10 -BatchSize 16
```
Tune the head / early stopping explicitly:
```powershell
.\.venv-gpu\Scripts\python.exe training\train_compatibility.py `
  --train datasets\processed\compatibility_train.jsonl `
  --val datasets\processed\compatibility_val.jsonl `
  --embeddings datasets\processed\embeddings.jsonl `
  --output backend\checkpoints\compatibility.pt `
  --epochs 25 --patience 5 --batch-size 64 --lr 3e-4 `
  --pooling mean_std_gated_cross --category-scale 0.1 --device cuda
```
The checkpoint stores `pooling`, `category_scale`, `category_init_std` and
`gate_init`; the backend reconstructs exactly that architecture. Delete stale
`.latest.pt` files when changing architecture, or the trainer will resume the
old weights and fail to load.
Resume after interruption:
```powershell
.\scripts\training\08_train_compatibility.ps1 -Resume backend\checkpoints\compatibility.latest.pt
```

## 5. Evaluation (real runs only)

### Held-out CNN categorizer (backend inference path)
```powershell
.\.venv\Scripts\python.exe evaluation\evaluate_categorizer.py `
    --checkpoint backend\checkpoints\categorizer.pt --check-image-hashes `
    --output evaluation\results\categorizer_test.json
```
Scores the held-out item split through `backend.models.categorizer.Categorizer.predict` (the same path the upload route uses), reports accuracy / per-class P-R-F1 / confusion matrix, and verifies item-id and exact image-hash non-overlap with train/val.

### Baselines + architecture ablation (identical splits)
```powershell
.\.venv-gpu\Scripts\python.exe evaluation\compatibility_baselines.py `
    --output evaluation\results\compatibility_baselines.json `
    --train-limit 8000 --val-limit 1000 --epochs 12 --batch-size 64 --device cuda
```
Produces split/label/overlap diagnostics, cheap baselines (random, rule, CLIP cosine, logistic regression), and trained ablations (MLP, no-cross, legacy cross, improved cross), plus mask-invariance and capacity probes.

### Catalog pseudo-outfits (weak supervision, current)
```powershell
.\scripts\training\09_evaluate_pseudo.ps1
```
This scores the held-out pseudo-outfits with the trained checkpoint and CLIP
embeddings and writes `evaluation/results/pseudo_outfits.json`. It reports
`evaluation: PSEUDO_OUTFIT_WEAK_SUPERVISION` and a warning. These are not
Polyvore benchmark numbers.

### Polyvore FITB / CP-AUC (blocked until official images exist)
```powershell
.\scripts\training\09_evaluate.ps1 -Images <image-root>
```
This runs FITB accuracy and CP-AUC using the trained compatibility checkpoint,
CLIP embeddings, and mapped categories. Reports are written to
`evaluation/results/fitb.json` and `evaluation/results/cp_auc.json`.
Use `-Limit 100` for a smoke run before the full evaluation.

Ablation can be run against a fixed wardrobe fixture with the trained checkpoint:
```powershell
.\.venv-gpu\Scripts\python.exe evaluation\ablation_study.py --wardrobe backend\data\wardrobe.db --checkpoint backend\checkpoints\compatibility.pt --output evaluation\results\ablation.json
```
Qualitative ratings remain explicitly pending until a real user rating session is available.

## 6. Load checkpoints

Place trained checkpoints at:
- `backend/checkpoints/categorizer.pt`
- `backend/checkpoints/compatibility.pt`

Restart backend. Check `/health` for `models.*.loaded`.

## 7. Reproducibility
- Set seeds in training scripts (`--seed`).
- Record dataset split, hyperparams, checkpoint hash, and actual metrics in `TEST_REPORT.md`.
- `datasets/`, `.venv-gpu/`, images, and `.pt` checkpoints are gitignored; only source code and evaluation JSON results are committed.
