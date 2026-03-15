# src/models/

ViT wrapper and baseline models.

Uses `torchvision.models.VisionTransformer` or `timm` — no custom ViT
from scratch. Also houses baseline model wrappers (CatBoost,
FT-Transformer, Random Forest) for comparison.

## Files

| File                     | Purpose              |
|--------------------------|----------------------|
| `__init__.py`            | Re-exports: InteractionMapViT, CatBoostBaseline, RandomForestBaseline, FTTransformerBaseline |
| `interaction_map_vit.py` | End-to-end InteractionMapEncoder + timm ViT model |
| `baselines.py`           | CatBoost, Random Forest, and FT-Transformer (rtdl) baseline wrappers |
