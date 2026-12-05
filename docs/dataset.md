# Dataset Preparation (Phase 1)

## Fashion Product Catalog (replacement dataset, integrated 2026-12-04)

**User-supplied source:** https://huggingface.co/datasets/ashraq/fashion-product-images-small - a mirror of Kaggle `paramaggarwal/fashion-product-images-small` (44,072 Myntra catalog products).

**Images actually used:** https://huggingface.co/datasets/benitomartin/fashion-product-images-small-384x512 - the same 44,072 rows with 384x512 JPEG images instead of 60x80. This derivative was chosen because 60x80 is too small for ResNet18/CLIP training. Recorded in `DECISIONS.md`.

**What this dataset provides:** product photographs plus `gender`, `masterCategory`, `subCategory`, `articleType`, `baseColour`, `season`, `year`, `usage`, `productDisplayName`.

**What it does NOT provide:** outfits, item pairings, compatibility labels, or FITB questions. It is a catalog, not an outfit benchmark. Therefore:
- The CNN categorizer and CLIP embeddings can be trained/extracted from real images.
- The Transformer compatibility model can only be trained on **weakly supervised pseudo-outfits** (see below).
- Polyvore FITB / CP-AUC metrics remain unavailable. Pseudo-outfit metrics are reported separately with an explicit `PSEUDO_OUTFIT_WEAK_SUPERVISION` label.

### Download and preparation

```powershell
# Resumable download of five parquet shards (~2.0 GB) into datasets/fashion_product/raw_384
.\.venv\Scripts\python.exe -m training.download_fashion_products

# Extract images, map categories, write metadata + ImageFolder tree + pseudo-outfits
.\scripts\training\03_prepare_fashion_products.ps1
```

Generated (gitignored):

| Path | Contents |
|------|----------|
| `datasets/fashion_product/raw_384/` | Raw parquet shards |
| `datasets/fashion_product/images/<id>.jpg` | Extracted real catalog images |
| `datasets/fashion_product/items.jsonl` | Per-item metadata, mapped category, item-level split |
| `datasets/fashion_product/summary.json` | Honest counts (kept/skipped/corrupt, categories, splits) |
| `datasets/fashion_product/categorizer/{train,val}/<Category>/` | ImageFolder tree (hard links) |
| `datasets/processed/compatibility_{train,val,test}.jsonl` | Weakly supervised pseudo-outfits |
| `datasets/processed/available_item_ids.json` | IDs with extracted images |

### Category mapping

`training/prepare_fashion_products.py` maps `articleType` to Tops / Bottoms / Shoes / Outerwear / Accessories. Non-fashion masters (Personal Care, Free Items, Sporting Goods, Home) and one-piece/unsupported articles (Dresses, Sarees, innerwear, nightwear, swimwear, accessories for shoes, etc.) are skipped and counted in `summary.json` - they are not silently relabelled.

### Pseudo-outfit weak supervision

`training/build_pseudo_outfits.py` composes positive outfits from real catalog items sharing gender family and usage, with a Tops+Bottoms+Shoes composition (optional Outerwear/Accessories). Negatives keep the identical category composition but replace one item with a same-category item from a different gender family or usage. Splits are assigned from the **image content hash** (`training/prepare_fashion_products.py`; repair with `training/regroup_splits_by_image.py`), so neither item ids nor byte-identical images appear in two splits. `split_dedupe_audit.json` records `groups_spanning_splits: 0`. These labels are heuristic, not human-curated.

Evaluate with `scripts/training/09_evaluate_pseudo.ps1`. The report is written to `evaluation/results/pseudo_outfits.json` and must never be presented as a Polyvore benchmark.

## Polyvore Outfits Dataset (Verified Sources)


**Primary source:** https://github.com/xthan/polyvore-dataset — Apache-2.0 license — dataset used in the ACM MM'17 paper *"Learning Fashion Compatibility with Bidirectional LSTMs"* (Han et al., 2017), [paper](https://arxiv.org/pdf/1707.05691.pdf).

**Other authorized mirrors:**
- Google Drive: https://drive.google.com/drive/folders/0B4Eo9mft9jwoVDNEWlhEbUNUSE0
- Original images (Kaggle): https://www.kaggle.com/datasets/dnepozitek/maryland-polyvore-images/data
- Code repository: https://github.com/xthan/polyvore

**Status (2026-12-05):** Metadata/splits are in `datasets/polyvore/` (gitignored). The previously supplied Re-PolyVore image mirror was removed at the user's request because it was too large, and no official Kaggle images are present. Polyvore FITB/CP-AUC therefore remain **BLOCKED**.

**Genuine-data feasibility (Task 4):** official Polyvore images (Kaggle, account/auth) are the only clean path; third-party re-hosted "Polyvore" mirrors have unclear licensing and many dead URLs and are not used. Catalog item ids do not match Polyvore ids, so catalog embeddings cannot substitute. Alternative datasets (Fashionpedia, DeepFashion, FashionGen) have attributes/segmentation but no human-curated outfit-compatibility labels. To unblock, place legally obtained images at `datasets/polyvore/images/` keyed by official item ids; `evaluation/evaluate_fitb.py` and `evaluate_cp_auc.py` then run unchanged, skipping and counting incomplete items.

## Download Instructions

```powershell
# Option A — clone the metadata repository (small)
git clone https://github.com/xthan/polyvore-dataset.git datasets/polyvore

# Option B — download original images from Kaggle (large; requires kaggle CLI + account)
# pip install kaggle
# kaggle datasets download -d dnepozitek/maryland-polyvore-images
# unzip into datasets/polyvore/images/
```

Place images so they are discoverable by item id `<set_id>_<index>.jpg` under
`datasets/polyvore/images/`. `training/dataset.py` also resolves images by
filename stem, so category-folder layouts with the same item-id filenames work
without copying data.

## Dataset Structure (verified from source README)

| File | Purpose |
|------|---------|
| `train_no_dup.json`, `valid_no_dup.json`, `test_no_dup.json` | Outfit splits: 17,316 / 1,497 / 3,076 outfits (21,889 total) |
| `fill_in_blank_test.json` | FITB questions: `question` (item sequence), `answers` (4 candidates, **first is correct**), 1-based `blank_position` in the original outfit. Loader also accepts README name `fill_in_the_blank_test.json`. |
| `fashion_compatibility_prediction.txt` | 7,076 lines: `label` (1 compatible / 0 incompatible) followed by item names. Loader also accepts README name `fashion-compatibility-prediction.txt`. |
| `category_id.txt` | Mapping from `categoryid` to category name (380 IDs; all observed IDs resolved) |

Outfit item JSON: `index`, `name`, `price`, `likes`, `image`, `categoryid`.

**Notes from source:** outfits are capped at first 8 items; non-fashion categories (background/text/decoration) were removed, so item indices may not be consecutive; original Polyvore URLs are no longer live — use the Kaggle image archive or the user-provided replacement.

## Category Mapping

`categoryid` values are mapped to the project's five wearable categories by `training/categories.py` using keyword rules over the names in `category_id.txt`:
- **Tops** — tops, shirts, tees, blouses, sweaters, t-shirts
- **Bottoms** — pants, jeans, skirts, shorts, trousers, leggings
- **Shoes** — shoes, sneakers, boots, heels, sandals, flats
- **Outerwear** — jackets, coats, blazers, cardigans, hoodies, parkas
- **Accessories** — bags, jewelry, hats, scarves, belts, sunglasses, watches

Non-wearable categories are dropped. Unmapped items are retained as `Other` for compatibility modeling but excluded from wardrobe candidate generation.

## Data Leakage Prevention

The dataset provides disjoint outfit splits. `training/preprocess.py` asserts no item id appears in more than one split; if an overlap is detected, the split is rejected with an explicit error rather than silently used.

## Positive / Negative Sample Generation

- **Positive:** every curated outfit in the train split.
- **Negative:** (1) replace one item with a random item of the same mapped category from another outfit; (2) mix items from two different outfits. Category structure preserved to keep negatives realistic. Label = 0.

## Demo Wardrobe

A synthetic demo wardrobe of 40 placeholder items (8 per category) is generated by `training/generate_demo_wardrobe.py` using PIL. **These are synthetic colored test fixtures, NOT real clothing photographs**, and are used only to exercise the upload→embed→recommend pipeline locally. Replace them with user-provided photographs for a real demonstration.

## Validation

Run metadata validation, then image validation once the replacement image root is available:
```powershell
.\.venv\Scripts\python.exe -m training.validate_dataset --root datasets/polyvore
.\.venv-gpu\Scripts\python.exe -m training.validate_dataset --root datasets/polyvore --images <image-root> --output datasets/polyvore/validation.json --strict
```

Last validated metadata result (2026-11-30): **METADATA_ONLY** — 0 errors, 0 leakage, all 380 category IDs resolved, FITB/CP files parse. Image check was SKIPPED because the official Kaggle archive was never downloaded; the temporary Re-PolyVore mirror has now been removed at the user's request.

## Evaluation Files

- FITB: `fill_in_blank_test.json` (alias accepted) → `evaluation/evaluate_fitb.py`
- CP AUC: `fashion_compatibility_prediction.txt` (alias accepted) → `evaluation/evaluate_cp_auc.py`

Both require a validated image root, CLIP embeddings, and a trained compatibility checkpoint. Exact commands are in `evaluation/README.md`.
