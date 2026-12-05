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

### 2026-12-04 | Replacement dataset = fashion-product catalog; compatibility trained on pseudo-outfits
- **Decision:** Use the user-supplied `ashraq/fashion-product-images-small` catalog, specifically its 384x512 derivative `benitomartin/fashion-product-images-small-384x512` (same 44,072 rows), for the CNN categorizer, CLIP embeddings and demo wardrobe. Because the catalog has **no outfit or compatibility labels**, the Transformer compatibility model is trained only on rule-generated pseudo-outfits from catalog metadata. Polyvore FITB/CP-AUC remain unavailable for this data.
- **Rationale:** The user selected this replacement dataset and approved weak supervision. The linked 60x80 images are too small for credible ResNet18/CLIP training; the 384x512 derivative preserves the same metadata. Pseudo-outfits keep positives and negatives category-identical and replace one item across gender family or usage, so the model cannot win by learning category composition alone.
- **Impact:** New reproducible scripts: `training/download_fashion_products.py`, `training/prepare_fashion_products.py`, `training/build_pseudo_outfits.py`, `evaluation/evaluate_pseudo_outfits.py`, and `scripts/training/03_prepare_fashion_products.ps1` / `09_evaluate_pseudo.ps1` / `run_fashion_products.ps1`. Pseudo-outfit metrics are labelled `PSEUDO_OUTFIT_WEAK_SUPERVISION` and must never be reported as Polyvore benchmark results. Catalog images and generated artifacts stay gitignored.

### 2026-12-05 | Categorizer class order canonicalized to deployment order
- **Decision:** `training/train_categorizer.py` now remaps ImageFolder targets to the canonical `CATEGORIES` order (`Tops, Bottoms, Shoes, Outerwear, Accessories`) before training, saves `class_to_idx` in the checkpoint, and `backend/models/categorizer.py` decodes logits using the checkpoint's stored order (validated as a permutation of the five categories).
- **Rationale:** `torchvision.datasets.ImageFolder` sorts class folders alphabetically, so the Trainer previously produced logits in `Accessories, Bottoms, Outerwear, Shoes, Tops` order while the API decoded them in `CATEGORIES` order. Training/validation accuracy looked correct because both used the same indices, but backend predictions were scrambled: a 300-image held-out check gave **6.3%** accuracy at ~0.98 mean confidence.
- **Impact:** All categorizer checkpoints must be retrained (or corrected) after this change. The API now trusts a checkpoint's explicit `class_to_idx` when present and rejects inconsistent category payloads. Regression tests cover the remap and checkpoint-order decoding.

### 2026-12-05 | Compatibility model remains a chance-level weak-supervision baseline
- **Decision:** Keep the 6-epoch pseudo-outfit compatibility result (**ROC AUC 0.508**, accuracy 50.00%) as the honest recorded baseline instead of reporting an improved score from a different negative scheme. Document the diagnosis rather than retuning until it looks better.
- **Rationale:** A synthetic separable-outfit check shows the Transformer + cross-attention + MLP head learns to 100% accuracy at `lr=1e-3`, and the original training loss does not explode at higher LRs, so the model and optimizer are functional. The limiting factor is the data signal: CLIP ViT-B/32 embeddings separate coarse article categories almost perfectly (99.5% top-1 category neighbor) but only weakly separate color (45.5%), and the positive/negative pseudo-outfits have nearly identical intra-outfit cosine similarity (0.694 vs 0.685). A linear probe on mean CLIP embeddings reaches only AUC 0.529 on the same split.
- **Impact:** Recommendations continue to rely on owned-wardrobe retrieval plus occasion/weather filtering; Transformer scores are used only when the checkpoint is loaded and must not be described as a validated compatibility model. Improving the metric would require richer supervision (real outfits or stronger negative construction), not just more epochs.
- **Superseded 2026-12-05:** The chance-level result was traced to an architecture defect (below), not only the data signal. A corrected architecture reaches test ROC AUC 0.833 under the same pseudo-outfit protocol.

### 2026-12-05 | Split leakage fixed: splits assigned by image content hash
- **Decision:** Assign item splits with `sha256(seed:image_md5)` instead of `sha256(seed:item_id)`. `training/prepare_fashion_products.py` now records `image_md5` and uses it for the split; `training/regroup_splits_by_image.py` repairs an existing catalog in place.
- **Rationale:** The catalog contains 616 duplicate-image groups (742 extra items) under different ids. Id-based hashing placed 259 groups (591 items) across split boundaries: 64 held-out test images were byte-identical to training images and 21 to validation images. That is genuine leakage and inflated held-out accuracy.
- **Impact:** Split counts remain ~80/10/10 (train 31,070 / val 3,927 / test 3,839). The regroup audit records 0 duplicate groups spanning splits. Categorizer and compatibility checkpoints trained on the old split are invalid and were retrained. `evaluation/evaluate_categorizer.py --check-image-hashes` re-verifies zero overlap on every run.

### 2026-12-05 | Compatibility architecture: masked mean+std pooling with gated cross-attention
- **Decision:** Replace the original "single learnable query cross-attends over the encoder output" head with `pooling="mean_std_gated_cross"`: concatenate masked mean and standard deviation of the encoded items with a gated cross-attention vector (`gate` initialized at 0), feed through the MLP. Shrink category embeddings (`category_scale=0.1`, init std 0.02) and add an input LayerNorm. Keep `pooling="cross"` for backward compatibility.
- **Rationale:** Controlled CPU probes showed the original architecture collapsed to a constant score (prediction std 0.000): a single cross-attention query with a full-scale `N(0,1)` category embedding drowned the projected CLIP signal, so gradients drove the head to the majority score. Mean+std pooling exposes the outfit-level spread that carries the actual signal; the gated cross-attention term can be learned if useful but starts at zero. Val AUC rose from ~0.51 to 0.83+ under the identical data and splits.
- **Impact:** Training and inference share the same `OutfitCompatibilityModel`; checkpoints store `pooling`, `category_scale`, `category_init_std` and `gate_init` so the wrapper reconstructs the exact architecture. Metrics remain **weak-supervision pseudo-outfit** numbers, never Polyvore FITB/CP-AUC.

### 2026-12-05 | Genuine outfit evaluation feasibility (Task 4)
- **Decision:** Keep Polyvore FITB/CP-AUC **BLOCKED** and continue to report only weak-supervision pseudo-outfit metrics. Do not substitute scraped or re-hosted Polyvore images, and do not claim any pseudo-outfit number is a FITB/CP-AUC result.
- **Assessment of genuine outfit sources:**
  - **Official Polyvore metadata/splits** (`xthan/polyvore-dataset`, Apache-2.0) are present locally: 3,076 FITB questions and 7,076 compatibility samples. They contain item **ids** only; the official images are distributed separately on Kaggle behind account/auth and are not in the repo. The catalog item ids do not overlap Polyvore ids, so catalog embeddings cannot be substituted.
  - **Third-party "Polyvore" mirrors on HuggingFace/GitHub** are mostly re-scraped or re-hosted copies with unclear provenance/licensing and frequently broken image URLs. Using them would introduce licensing risk and unverifiable data, so they are not used.
  - **Alternative labeled datasets** (Fashionpedia, DeepFashion, FashionGen) have segmentation/attributes or generated garments but no human-curated outfit-compatibility labels, so they cannot produce FITB/CP-AUC.
- **What would unblock it (user action):** legally obtained Polyvore images placed at `datasets/polyvore/images/` keyed by the official item ids. The existing `evaluation/evaluate_fitb.py` / `evaluate_cp_auc.py` scripts and CLI commands then run unchanged; incomplete items are skipped and counted.
- **Impact:** Independent item-level splits are preserved (no outfit or item crosses train/val/test). The limitation is documented in `TEST_REPORT.md`, `evaluation/README.md`, `docs/dataset.md` and the final delivery report.

### 2026-12-05 | Outerwear class-imbalance experiments (validation-selected)
- **Decision:** Evaluate `--class-weighted` (`imbalance_power=0.5`), `--balanced-sampler`, and `--strong-aug` (`ColorJitter` + `RandomRotation(10)`) strictly on the validation split (`3,927` items, `28` Outerwear), preserving the previous unweighted checkpoint at `backend/checkpoints/categorizer.backup_prev.pt`. Promote the validation-best macro-F1 model (`--class-weighted --strong-aug --select-by macro_f1`, epoch 4) to `backend/checkpoints/categorizer.pt`.
- **Rationale:** On validation, class-weighted + strong augmentation raised `val_macro_f1` (`0.9141 -> 0.9188`) and `val_outerwear_f1` (`0.6038 -> 0.6471`), whereas balanced oversampling overfit on the 245 unique Outerwear images (`val_macro_f1` peaked at `0.9087` in epoch 1). On the held-out test set (`3,839` items, `26` Outerwear), the promoted checkpoint raised Outerwear recall (`0.4615 -> 0.5385`) at lower Outerwear precision (`0.6000 -> 0.4828`, F1 `0.5091`), with `97.99%` overall accuracy. We do not revert based on the held-out test set.
- **Impact:** Both validation and held-out metrics are reported transparently; further Outerwear gains require more unique Outerwear training images rather than loss reweighting alone.

### 2026-12-05 | Category-aware occasion constraints and configurable soft reranking
- **Decision:** Update `backend/utils/occasion_filter.py` to disallow `party`-tagged items in `Formal` recommendations when compliant candidates exist, with graceful fallback (`fallback` annotation) when no compliant items exist; make reranking weight configurable via `settings.occasion_rerank_weight` (default `0.35`).
- **Rationale:** Extended context evaluation previously showed `16` `party`-tagged items appearing in `Formal` recommendations under pure soft reranking.
- **Impact:** In `evaluation/results/extended_context_eval.json` (36 runs), `total_occasion_rule_violations` dropped from `16` to `0`, and occasion match rates improved across `Casual` (`0.5667 -> 0.6333`), `Formal` (`0.4111 -> 0.4445`), and `Party` (`0.1778 -> 0.2222`), while preserving `0` weather violations and `100%` wardrobe coverage.


