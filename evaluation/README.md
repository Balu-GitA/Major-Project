# Evaluation (Phase 10)

No evaluation metrics are fabricated. FITB and CP-AUC are real offline runs
using the trained compatibility checkpoint, CLIP embeddings, and a validated
image root. Questions/samples without complete embeddings are
skipped and counted in the report.

## Current dataset note
The replacement is a **fashion-product catalog** with no outfit labels, so
Polyvore FITB/CP-AUC cannot run on it. Compatibility evaluation on the catalog
is weak supervision over rule-generated pseudo-outfits and is reported
separately as `PSEUDO_OUTFIT_WEAK_SUPERVISION`:

```powershell
.\scripts\training\09_evaluate_pseudo.ps1
# report: evaluation/results/pseudo_outfits.json
```

Never present pseudo-outfit numbers as FITB or CP-AUC benchmark results.

### Pseudo-outfit baseline (actual, leak-free splits)
The original 6-epoch run scored **ROC AUC 0.508 / accuracy 50.00%** — chance
level — because the cross-attention-only head collapsed to a constant score.
That was an architecture defect, not only a data limitation. After the head was
replaced with masked mean+std pooling plus a gated cross-attention term (see
`DECISIONS.md`), the same data/splits/protocol gives:

| Model | Held-out test ROC AUC | Accuracy @ 0.5 |
| --- | --- | --- |
| Random | 0.486 | 48.3% |
| Rule (color harmony + composition) | 0.466 | 50.0% |
| CLIP mean pairwise cosine | 0.565 | 50.0% |
| Logistic regression (mean+std, C=0.01) | 0.685 | 63.6% |
| **Transformer mean+std + gated cross-attention (checkpoint)** | **0.833** | **76.1%** |

The trained model beats every baseline on the identical held-out pseudo-outfit
split (`datasets/processed/compatibility_test.jsonl`, 1,500 positives + 1,500
matched negatives, item ids disjoint from train/val). It must still be described
as **weak supervision**: labels are rule-generated from catalog metadata
(same gender family + usage + composition; negatives replace one same-category
item across gender/usage). These are never Polyvore FITB/CP-AUC numbers.

### Architecture ablation (identical 8,000-train / 1,500-val / 3,000-test split)
| Model | Val AUC | Test AUC |
| --- | --- | --- |
| MLP on masked mean embedding | 0.690 | 0.641 |
| Transformer encoder, no cross-attention | 0.551 | 0.515 |
| Transformer, legacy single-query cross-attention | 0.540 | 0.501 |
| Transformer, mean+std + gated cross-attention | 0.821 | 0.800 |
| **Full trained checkpoint (24,000 train items)** | — | **0.833** |

The capacity check trains on 128 real pseudo-outfits: every variant reaches
train AUC 0.98-1.00, but held-out AUC stays near chance. This shows the models
are not broken; the ceiling is the weak label signal. The corrected pooling is
what lifts the full model above chance and above logistic regression.

### Split leakage fixed
The catalog contains duplicate images under different ids. Splits are now
assigned by image content hash, so no image can appear in more than one split.
`training/regroup_splits_by_image.py` records the audit
(`groups_spanning_splits: 0`); `evaluation/evaluate_categorizer.py
--check-image-hashes` re-verifies it for the CNN. Numbers reported above and in
`TEST_REPORT.md` are from the corrected splits.

### Reproduce baselines and diagnostics
```powershell
.\.venv-gpu\Scripts\python.exe evaluation\compatibility_baselines.py `
    --output evaluation\results\compatibility_baselines.json
```
The report includes split/label counts, item-overlap checks, pairing diagnostics,
the cheap baselines above, the trained MLP / no-cross / cross / improved-cross
comparison, a mask-invariance check, and a small overfit capacity test.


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
