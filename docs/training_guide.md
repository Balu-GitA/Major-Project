# Training Guide

## Important
- Training is offline (local GPU or Colab). **Never train during API requests**.
- No fabricated metrics. Record actual outputs only.
- The previously used Re-PolyVore image mirror was removed at the user's request (too large). A replacement image dataset is **pending**; do not train or report metrics until it is supplied and validated (see `DECISIONS.md`). Items without a matching image/embedding are skipped and counted in evaluation, never invented.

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

Metadata/splits: `datasets/polyvore/` (gitignored).
Replacement images: **pending** — the user will supply a new image dataset. Place it in
any folder layout that exposes item ids as filename stems (e.g.
`images/<set_id>/<index>.jpg` or category folders containing
`<set_id>_<index>.jpg`); `training/dataset.py` resolves both.

Validate metadata plus image availability once images are in place:
```powershell
.\scripts\training\04_validate_dataset.ps1 -Images <image-root>
```
For strict mode (missing images become errors):
```powershell
.\scripts\training\04_validate_dataset.ps1 -Images <image-root> -Strict
```

Preprocess (compatibility samples and available-image id lists):
```powershell
.\scripts\training\05_preprocess.ps1 -Images <image-root>
```
Writes `compatibility_train.jsonl`, `compatibility_val.jsonl`,
`available_item_ids.json`, and `missing_item_ids.json` under
`datasets/processed/`.

## 2. CNN Categorizer (ResNet18 / MobileNetV2)

The trainer consumes an ImageFolder root with `train/` and `val/` subfolders,
each containing one folder per category (Tops, Bottoms, Shoes, Outerwear,
Accessories). When the replacement dataset arrives, either use it directly if
it is already in that layout or add a small converter from the metadata splits.

Train with 4 GB VRAM defaults (AMP + gradient accumulation + batch 8):
```powershell
.\scripts\training\06_train_categorizer.ps1 -DataRoot <imagefolder-root> -Epochs 10 -Backbone resnet18
```
Resume after interruption (uses `.latest.pt` by default):
```powershell
.\scripts\training\06_train_categorizer.ps1 -DataRoot <imagefolder-root> -Resume backend\checkpoints\categorizer.latest.pt
```
Checkpoint includes `model_state_dict`, `backbone`, `categories`,
`best_val_acc`, `history`, hyperparams, and recovery state in the latest file.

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

Architecture: input projection + category embeddings + Transformer encoder
(self-attention with padding mask) + learnable cross-attention query + MLP +
sigmoid.

Train with 4 GB VRAM defaults:
```powershell
.\scripts\training\08_train_compatibility.ps1 -Epochs 10 -BatchSize 16
```
Resume after interruption:
```powershell
.\scripts\training\08_train_compatibility.ps1 -Resume backend\checkpoints\compatibility.latest.pt
```

## 5. Evaluation (real runs only)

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
