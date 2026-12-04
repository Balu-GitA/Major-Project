# Evaluation (Phase 10)

No evaluation metrics are fabricated. FITB and CP-AUC are real offline runs
using the trained compatibility checkpoint, CLIP embeddings, and a validated
image root. Questions/samples without complete embeddings are
skipped and counted in the report.

## Prerequisites
1. Polyvore metadata in `datasets/polyvore/` (see `docs/dataset.md`).
2. A validated replacement image root (the user will supply it; the previous Re-PolyVore mirror was removed).
3. CLIP embeddings at `datasets/processed/embeddings.jsonl` (run `scripts/training/07_extract_embeddings.ps1`).
4. Trained checkpoint at `backend/checkpoints/compatibility.pt` (run `scripts/training/08_train_compatibility.ps1`).

## Commands
```powershell
$common = @(
    "--dataset", "datasets/polyvore",
    "--images", "<image-root>",
    "--embeddings", "datasets/processed/embeddings.jsonl",
    "--checkpoint", "backend/checkpoints/compatibility.pt",
    "--device", "cuda"
)

.\.venv-gpu\Scripts\python.exe evaluation\evaluate_fitb.py @common --output evaluation\results\fitb.json
.\.venv-gpu\Scripts\python.exe evaluation\evaluate_cp_auc.py @common --output evaluation\results\cp_auc.json
```

Or run both:
```powershell
.\scripts\training\09_evaluate.ps1 -Images <image-root>
# smoke run: .\scripts\training\09_evaluate.ps1 -Images <image-root> -Limit 100
```

Ablation (weather/occasion on/off) still requires a fixed wardrobe fixture and
is reported as PENDING until that reproducible session is run:
```powershell
.\.venv-gpu\Scripts\python.exe evaluation\ablation_study.py --wardrobe <demo-wardrobe-db-or-fixture> --checkpoint backend\checkpoints\compatibility.pt --output evaluation\results\ablation.json
```

## Required reporting
- Record actual command, date, dataset split, checkpoint hash, and raw output.
- If not run, keep status `PENDING` in `TEST_REPORT.md` with the blocker reason.
- Never substitute heuristic scores for trained-model metrics.
