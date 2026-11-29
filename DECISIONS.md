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
