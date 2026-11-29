# Literature Review (Phase 11 draft - verify citations before final submission)

## Scope
This review positions the project among fashion compatibility/recommendation systems. Bibliographic details should be verified against original papers before academic submission.

## Key Related Work
1. **FashionNet (Liu et al., 2016, CVPR)** - Deep fashion attributes/landmarks; strong visual representation but not a personal wardrobe outfit recommender with live context.
2. **Learning Fashion Compatibility with Bidirectional LSTMs (Han et al., 2017, ACM MM)** - Polyvore outfit compatibility using BiLSTM; introduced widely used Polyvore dataset/protocol.
3. **POG: Personalized Outfit Generation (Chen et al., 2019, KDD)** - Personalized outfit generation from large catalogs; e-commerce oriented.
4. **Learning Type-Aware Embeddings for Fashion Compatibility (Vasileva et al., 2018, ECCV)** - Type-aware embedding spaces improve compatibility; catalog/item-pair focus.
5. **OutfitTransformer / Transformer-based outfit models (recent literature)** - Use attention/transformers for set compatibility; inspires transformer encoder + attention aggregation.

## Gap / Motivation
Most prior systems target e-commerce catalog recommendation or offline compatibility benchmarks. Gap addressed by this project: a **local-first personal wardrobe** app where users upload own items, get automatic categorization, CLIP embeddings, Transformer compatibility scoring, and weather+occasion-aware recommendations constrained to owned items.

## Proposed System Positioning
- Input: user-owned wardrobe images (not shopping catalog).
- Representation: fine-tuned CNN category + frozen CLIP ViT-B/32 embedding.
- Compatibility: Transformer encoder + learnable cross-attention query + MLP+sigmoid.
- Context: OpenWeatherMap/manual fallback + occasion (Casual/Formal/Party).
- Output: top-K owned-item outfits with score and explanation.

## Integrity Note
This document is a positioning draft. Final submission must verify citations, DOIs, years, and claim scope; do not claim conclusive novelty without full systematic review.