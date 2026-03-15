# src/encoding/

Tabular-to-image encoders — the core research contribution.

Maps tabular feature vectors to image-like tensors that a ViT can process.
Three planned encoder types:

1. **Interaction maps** (`interaction_map.py`) — d x d pairwise feature
   interaction matrices. Primary research focus.
2. **Learned feature layouts** (`layout.py`) — layout network assigns
   spatial coordinates to features.
3. **Dataset-conditioned layouts** — meta-learning style, layout adapts
   per dataset.

## Files

| File                 | Purpose              |
|----------------------|----------------------|
| `__init__.py`        | Re-exports: InteractionMapEncoder |
| `interaction_map.py` | Interaction map encoder: d x d pairwise feature interactions (elementwise_product, cosine_similarity, bilinear, mlp), zero-padded to grid_size x grid_size |
