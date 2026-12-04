# DECISIONS.md

# Technical Decisions and Deviations

## Format
Each entry: Date | Decision | Rationale | Impact

## Entries

### 2026-11-29 | Local repo initialized under D:\balu\Major-Project (not D:\Major)
- **Decision:** Build the fashion project in a new folder `D:\balu\Major-Project`; leave the existing PR-review project in `D:\Major` untouched.
- **Rationale:** User explicitly directed "only do it under balu dont touch the major folder under d". D:\Major held a different, complete project with a different remote.
- **Impact:** Fashion project has its own git repo, remote `Balu-GitA/Major-Project`, and identity `iamdineshreddy / madduladineshreddy78@gmail.com`.

### 2026-11-29 | Remote `plan.md` merged via pull (unrelated histories)
- **Decision:** `git pull origin main --allow-unrelated-histories` before pushing Phase 0.
- **Rationale:** Remote had 1 pre-existing commit (`plan.md`); push was rejected. Merging preserves both histories (no force push / rewrite).
- **Impact:** Remote `plan.md` retained in history; local `PROJECT_PLAN.md` is the immutable blueprint.

### 2026-11-29 | Polyvore metadata downloaded; images/checkpoints still pending
- **Decision:** Download official Polyvore metadata/splits from `xthan/polyvore-dataset` (Apache-2.0) into local `datasets/polyvore/` for evaluation prep; keep `datasets/` gitignored. Do **not** download Kaggle images (requires account/auth) and do **not** fabricate trained checkpoints/metrics.
- **Rationale:** User asked to download what can be downloaded. Metadata/txt/json splits are publicly available; image archive and model training require external credentials/compute.
- **Impact:** FITB/CP evaluation scripts can detect dataset files but remain **PENDING** until Kaggle images are placed and trained checkpoints exist in `backend/checkpoints/`. No fabricated metrics.

### 2026-11-29 | Synthetic demo wardrobe of 40 placeholder images
- **Decision:** Generate 40 clearly-labeled SYNTHETIC placeholder images (8 per category) via `training/generate_demo_wardrobe.py` for pipeline testing.
- **Rationale:** Need a 30–50 item demo wardrobe to exercise upload→embed→recommend without fabricating real fashion photos or claiming dataset downloads.
- **Impact:** Images are runtime-only (gitignored), labeled "SYNTHETIC" on the image itself; must be replaced with user-provided photos for a genuine demo.

### 2026-11-29 | CLIP installed from OpenAI GitHub
- **Decision:** Install `clip` via `pip install git+https://github.com/openai/CLIP.git` in the venv.
- **Rationale:** Needed for Phase 5 embeddings; package not in PyPI as `clip` for this environment.
- **Impact:** `backend/requirements.txt` documents the source; offline/locked environments need the wheel prebuilt.

### 2026-11-29 | Heuristic recommendation fallback when model/checkpoint unavailable
- **Decision:** Recommendation engine returns a heuristic score (occasion-weighted) when Transformer checkpoint or embeddings are unavailable, and labels `score_source` as `heuristic`.
- **Rationale:** The app must remain functional for demo without trained checkpoints; but it must not fabricate "trained model" scores.
- **Impact:** Responses include `model_loaded`/`model_error`. Real Transformer scoring is used only when checkpoint+embeddings are present. This is documented as a temporary fallback, not a final evaluation result.

### 2026-11-30 | Filename aliases accepted for FITB and compatibility files
- **Decision:** `PolyvoreDataset` accepts both actual archive names (`fill_in_blank_test.json`, `fashion_compatibility_prediction.txt`) and README names (`fill_in_the_blank_test.json`, `fashion-compatibility-prediction.txt`).
- **Rationale:** The downloaded `polyvore.tar.gz` uses different filenames from the repository README; treating either as valid avoids false failures without modifying the dataset.
- **Impact:** Validation and training scripts work with the real downloaded archive; `docs/dataset.md` documents both names.

### 2026-11-30 | FITB blank_position interpreted as 1-based original-outfit index
- **Decision:** Validation accepts `1 <= blank_position <= len(question)+1`, not `0-based` into the question list.
- **Rationale:** Dataset sample analysis showed all 530 apparent out-of-range cases are exactly `len(question)+1`, i.e. the blank is the final item of the original outfit.
- **Impact:** 0 malformed FITB records reported; no dataset records were altered.

### 2026-11-30 | Image validation explicitly SKIPPED (no `images/` directory)
- **Decision:** Do not report missing/corrupt image counts. `training/validate_dataset.py` records `SKIPPED_NO_IMAGE_ROOT` when `datasets/polyvore/images/` is absent; `--require-images --strict` intentionally fails.
- **Rationale:** Kaggle images require account/auth and were not downloaded. Fabricating counts or claiming validation would be dishonest.
- **Impact:** Phase 1 is complete against the plan criteria (download instructions, splits, samples, 30–50 demo images), but image-level validation and Phase 10 metrics remain blocked.

### 2026-11-30 | Colab notebooks tracked as deliverables
- **Decision:** Removed the ignore rule for `training/notebooks/*.ipynb`; added three runnable notebooks and a README.
- **Rationale:** `PROJECT_PLAN.md` §13 requires `training/notebooks/` Colab notebooks for offline training.
- **Impact:** Notebooks are committed; `.pt` checkpoints and dataset images remain gitignored.

### 2026-12-01 | Local image-source approval superseded (Re-PolyVore removed)
- **Decision:** An earlier approval to train from a Re-PolyVore image mirror is **superseded and withdrawn**. At the user's request ("delete the work related to that dataset it is too big i will give you other dataset"), all Re-PolyVore-specific project artifacts were removed. A replacement image dataset will be provided by the user.
- **Rationale:** The user withdrew approval because the dataset was too large; keeping dataset-specific code and derived artifacts would misrepresent available data.
- **Impact:** The Re-PolyVore-specific adapter, hard-linked dataset tree, derived available/missing item-ID manifests, validation report, and unverified checkpoints from the cancelled run were deleted. Dataset-agnostic tooling (GPU env, AMP/gradient accumulation/checkpoint recovery, real FITB/CP-AUC scripts, generic stem-based image resolution) was retained. The external source folder remains outside the repo and was not deleted. Image-level validation, preprocessing, embeddings, training and real metrics are PENDING until the replacement dataset is provided.

### 2026-12-01 | Separate CUDA environment and 4 GB VRAM safeguards
- **Decision:** Keep the existing CPU `.venv` untouched and configure a separate `.venv-gpu` with CUDA-enabled PyTorch from `https://download.pytorch.org/whl/cu126`. `torchaudio` is omitted because no cp315 Windows wheel is published. Training scripts gain AMP, gradient accumulation, small default batches, worker/pinning controls, latest-checkpoint recovery, and explicit resume.
- **Rationale:** The local RTX 3050 Laptop GPU has 4 GB VRAM and driver 610.91 (compute capability 8.6). A separate environment avoids breaking the already-passing app/test environment; cu126 wheels are available for Python 3.15.
- **Impact:** GPU scripts live under `scripts/training/`; exact versions and smoke-test results are recorded in `TEST_REPORT.md` after verification. Checkpoints and datasets remain gitignored.

