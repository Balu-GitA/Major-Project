# Literature Review

This project positions itself against prior work in fashion recommendation and compatibility modeling. The literature review is a living document; bibliographic details must be verified before making academic claims.

## Related Architectures

- **FashionNet** — joint prediction of clothing attributes and landmarks; basis for attribute-aware fashion understanding.
- **POG (Pose-guided Feature Alignment / Pose-aware Graph)** — uses pose and local features for compatibility.
- **Item-to-Set Metric Learning** — learns a metric between a candidate item and a set (outfit) for Fill-In-The-Blank and compatibility prediction.
- **History-Aware Transformer** — Transformer-based outfit encoder with attention; inspiration for our bottom-level outfit encoder with learnable cross-attention query.

## Proposed Differentiation

Unlike the above, this project:
1. Operates on a user's own uploaded wardrobe photos (not e-commerce catalogs).
2. Automatically categorizes items via fine-tuned CNN (no manual tagging).
3. Uses frozen CLIP ViT-B/32 embeddings for style representation.
4. Combines Transformer compatibility scoring with live weather + occasion context.
5. Is delivered as a complete local-first web application.

## Research Gap

Limited published work combines all of the above in a single deployable wardrobe system. This project does not claim to have conclusively established the gap without a full literature review; see `docs/literature_review.md` for ongoing positioning.
