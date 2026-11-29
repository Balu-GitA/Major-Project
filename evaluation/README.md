# Evaluation (Phase 10) — PENDING until data/checkpoints available

No evaluation metrics are fabricated. Run these only after:
1. Polyvore dataset downloaded (see `docs/dataset.md`).
2. Trained checkpoints placed in `backend/checkpoints/`.

## Commands
```powershell
# FITB (Fill-In-The-Blank)
.\.venv\Scripts\python.exe evaluation/evaluate_fitb.py --dataset datasets/polyvore --checkpoint backend/checkpoints/compatibility.pt --output evaluation/results/fitb.json

# CP-AUC (Compatibility Prediction)
.\.venv\Scripts\python.exe evaluation/evaluate_cp_auc.py --dataset datasets/polyvore --checkpoint backend/checkpoints/compatibility.pt --output evaluation/results/cp_auc.json

# Ablation (with vs without weather/occasion conditioning)
.\.venv\Scripts\python.exe evaluation/ablation_study.py --wardrobe <demo-wardrobe-db-or-fixture> --output evaluation/results/ablation.json
```

## Required reporting
- Record actual command, date, dataset split, checkpoint, and raw output.
- If not run, keep status `PENDING` in `TEST_REPORT.md` with blocker reason.