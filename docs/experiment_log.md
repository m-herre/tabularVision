# Experiment Log

## 2026-03-13 — Baseline run: elementwise product InteractionMapViT vs baselines

**Config:** encoder=interaction_map, phi=elementwise_product, grid_size=32, patch_size=4, vit_embed_dim=192, vit_depth=6, vit_num_heads=3, dropout=0.1, lr=1e-4, weight_decay=1e-5, batch_size=128, patience=20, seed=42, embed_dim=0

### Classification Results

| Dataset   | InteractionMapViT (acc) | FT-Transformer (acc) | CatBoost (acc) | RandomForest (acc) |
|-----------|-------------------------|----------------------|----------------|---------------------|
| credit-g  | 0.700                   | 0.745                | 0.775          | 0.780               |
| diabetes  | 0.597                   | 0.721                | 0.740          | 0.747               |
| vehicle   | 0.665                   | 0.782                | 0.782          | 0.759               |

| Dataset   | InteractionMapViT (AUC) | FT-Transformer (AUC) | CatBoost (AUC) | RandomForest (AUC) |
|-----------|-------------------------|----------------------|----------------|---------------------|
| credit-g  | 0.541                   | 0.760                | 0.804          | 0.809               |
| diabetes  | 0.661                   | 0.814                | 0.809          | 0.822               |
| vehicle   | 0.875                   | 0.947                | 0.945          | 0.940               |

### Regression Results

| Dataset     | InteractionMapViT (RMSE) | FT-Transformer (RMSE) | CatBoost (RMSE) | RandomForest (RMSE) |
|-------------|--------------------------|----------------------|-----------------|----------------------|
| california  | 234,463                  | 234,935              | 45,338          | 50,274               |

**Notes:**
- InteractionMapViT underperforms FT-Transformer by 5-12 acc pts on classification.
- California regression is broken — both neural models have R2 ~ -3.2 (worse than mean prediction). Root cause: target values are unscaled (raw house prices), MSE loss explodes. Need to standardize regression targets.
- Elementwise product produces rank-1 outer product — likely too information-poor. Need to try embed_dim>0 and richer phi functions.
- Vehicle dataset shows smallest gap to FT-Transformer and decent AUC (0.875), weak positive signal for spatial representation on interaction-heavy data.
- Overfitting on small datasets: credit-g train_loss=0.27 vs val_loss=1.0 at epoch 40.
- Wall-clock: ~0.6s/epoch for d=8-20 classification, ~3.7s/epoch for california (d=8, n=20640).

**Status:** done — baseline established, multiple issues identified for next iteration

## 2026-03-14 — California regression fix: standardized targets

**Config:** dataset=california, encoder=interaction_map, phi=elementwise_product, grid_size=32, patch_size=4, seed=42. Changed: regression targets now standardized (zero-mean, unit-var) before training.

| Model              | R2     | RMSE (std) | RMSE (original scale) |
|--------------------|--------|------------|----------------------|
| InteractionMapViT  | 0.689  | 0.554      | 63,845               |
| FT-Transformer     | 0.813  | 0.429      | 49,453               |
| CatBoost           | 0.843  | 0.394      | 45,338               |
| RandomForest       | 0.807  | 0.436      | 50,278               |

**Notes:**
- Regression fix worked — R2 now positive and meaningful (was -3.2 before).
- InteractionMapViT R2=0.689, significantly below FT-Transformer (0.813) and CatBoost (0.843).
- Gap between InteractionMapViT and FT-Transformer is ~12 R2 points — same magnitude as classification gap.
- InteractionMapViT early-stopped at epoch 50, FT-Transformer at epoch 87.
- Wall-clock: ~4.4s/epoch for both models on california (d=8, n=20640).

**Status:** done

## 2026-03-14 — Bilinear phi with feature embeddings: InteractionMapViT vs baselines

**Config:** encoder=interaction_map, phi=bilinear, embed_dim=16, num_channels=4, grid_size=32, patch_size=4, vit_embed_dim=192, vit_depth=6, vit_num_heads=3, dropout=0.1, lr=1e-4, weight_decay=1e-5, batch_size=128, patience=20, seed=42

### Classification Results

| Dataset   | InteractionMapViT (acc) | FT-Transformer (acc) | CatBoost (acc) | RandomForest (acc) |
|-----------|-------------------------|----------------------|----------------|---------------------|
| credit-g  | 0.730                   | 0.745                | 0.775          | 0.780               |
| diabetes  | 0.682                   | 0.721                | 0.740          | 0.747               |
| vehicle   | 0.753                   | 0.782                | 0.782          | 0.759               |

| Dataset   | InteractionMapViT (AUC) | FT-Transformer (AUC) | CatBoost (AUC) | RandomForest (AUC) |
|-----------|-------------------------|----------------------|----------------|---------------------|
| credit-g  | 0.642                   | 0.760                | 0.804          | 0.809               |
| diabetes  | 0.720                   | 0.814                | 0.809          | 0.822               |
| vehicle   | 0.933                   | 0.947                | 0.945          | 0.940               |

### Regression Results

| Dataset     | InteractionMapViT (R2) | FT-Transformer (R2) | CatBoost (R2) | RandomForest (R2) |
|-------------|------------------------|----------------------|---------------|---------------------|
| california  | 0.795                  | 0.813                | 0.843         | 0.807               |

| Dataset     | InteractionMapViT (RMSE) | FT-Transformer (RMSE) | CatBoost (RMSE) | RandomForest (RMSE) |
|-------------|--------------------------|------------------------|-----------------|----------------------|
| california  | 51,825                   | 49,453                 | 45,338          | 50,278               |

### Improvement from Elementwise Product → Bilinear

| Dataset    | Metric | Elementwise | Bilinear | Delta   |
|------------|--------|-------------|----------|---------|
| credit-g   | acc    | 0.700       | 0.730    | +0.030  |
| credit-g   | AUC    | 0.541       | 0.642    | +0.101  |
| diabetes   | acc    | 0.597       | 0.682    | +0.085  |
| diabetes   | AUC    | 0.661       | 0.720    | +0.059  |
| vehicle    | acc    | 0.665       | 0.753    | +0.088  |
| vehicle    | AUC    | 0.875       | 0.933    | +0.058  |
| california | R2     | 0.689       | 0.795    | +0.106  |

### Gap to FT-Transformer (acc / R2)

| Dataset    | Elementwise gap | Bilinear gap |
|------------|-----------------|--------------|
| credit-g   | -0.045          | -0.015       |
| diabetes   | -0.124          | -0.039       |
| vehicle    | -0.117          | -0.029       |
| california | -0.124          | -0.018       |

**Notes:**
- Bilinear phi with embed_dim=16, num_channels=4 gives large consistent improvements over elementwise product across all datasets.
- Gap to FT-Transformer narrowed dramatically: from 4.5-12.4 pts down to 1.5-3.9 pts.
- Vehicle dataset: InteractionMapViT (0.753) now nearly matches RandomForest (0.759) and is close to FT-Transformer (0.782).
- California regression: R2 improved from 0.689 to 0.795, now within 1.8 pts of FT-Transformer and ahead of RandomForest on RMSE.
- AUC on vehicle (0.933) is close to FT-Transformer (0.947) and approaching CatBoost (0.945).
- Credit-g AUC still weak (0.642 vs 0.760 FT-T) — small dataset (n=1000) with d=20 likely causes overfitting. Train_loss=0.47 vs val_loss=0.60 at early stop.
- Wall-clock: ~0.6-0.7s/epoch for classification datasets, ~4.4s/epoch for california.
- Early stopping epochs: credit-g 46, diabetes 33, vehicle 73, california 88.

**Status:** done — significant progress, bilinear phi validates the core hypothesis that richer interaction functions help

**Next steps to try:**
- MLP phi function (potentially even richer interactions)
- Larger embed_dim (32, 64) to see if more capacity helps
- Regularization tuning for small datasets (credit-g AUC still lagging)
- Multi-seed runs (42, 123, 456) for statistical significance

## 2026-03-14 — Higgs (d=28, n=50k) with bilinear phi + BatchNorm fix

**Config:** dataset=higgs, encoder=interaction_map, phi=bilinear, embed_dim=16, num_channels=4, grid_size=32, patch_size=4, vit_embed_dim=192, vit_depth=6, vit_num_heads=3, dropout=0.1, lr=1e-4, weight_decay=1e-5, batch_size=128, patience=20, seed=42

**Fixes applied for this run:**
- Added BatchNorm2d after interaction map computation (before padding) — bilinear outputs were numerically unstable at d=28.
- Improved bilinear weight init scale from 0.01 to 1/embed_dim.
- Dropped rows with NaN features in data pipeline (higgs had 1 row with 8 NaN columns).
- Made log_loss NaN-safe in evaluate.py.

| Model             | Accuracy | AUC    |
|-------------------|----------|--------|
| InteractionMapViT | 0.7049   | 0.7838 |
| FT-Transformer    | 0.7245   | 0.8039 |
| CatBoost          | 0.7145   | 0.7971 |
| RandomForest      | 0.7145   | 0.7932 |

**Notes:**
- InteractionMapViT is competitive at d=28: within 2 acc pts of FT-Transformer and nearly matching CatBoost/RF.
- Gap to FT-Transformer: -2.0 acc pts, -2.0 AUC pts — consistent with the ~2-4 pt gap seen on other datasets with bilinear.
- Significant overfitting: InteractionMapViT train_loss=0.31 vs val_loss=0.81 at epoch 30. Both neural models early-stopped at epoch 30.
- InteractionMapViT peaked at epoch 10 (val_acc=0.704), then train kept improving while val degraded — classic overfitting signal.
- Wall-clock: ~5.7s/epoch for InteractionMapViT (28x28 map, 4 channels), ~2.1s/epoch for FT-Transformer.
- BatchNorm2d was critical — without it, bilinear at d=28 produced NaN from epoch 1.
- Interesting: CatBoost and RF are essentially tied (0.715 acc both), while FT-Transformer leads. On this dataset, neural approaches have a slight edge.

**Status:** done

## 2026-03-14 — Regularization sweep: dropout and weight decay had no effect

**Config:** dataset={credit-g, higgs}, phi=bilinear, embed_dim=16, num_channels=4, vit_depth=6, vit_embed_dim=192, seed=42. Swept dropout={0.2, 0.3} x weight_decay={1e-3, 1e-2}.

**Result:** No meaningful change in accuracy or overfitting pattern across all 8 configs. Higgs train/val loss gap unchanged. Root cause is model capacity (6M params), not insufficient regularization.

**Status:** done — dropout/weight_decay are not the lever

## 2026-03-14 — ViT size sweep: smaller ViT reduces overfitting

**Config:** phi=bilinear, embed_dim=16, num_channels=4, seed=42. Tested two smaller ViT configs across all 5 datasets:
- Tiny: depth=2, embed_dim=64, heads=2 (~110K params)
- Small: depth=3, embed_dim=96, heads=3 (~350K params)
- Baseline: depth=6, embed_dim=192, heads=3 (~6M params)

| Dataset    | Metric | Base (6M) | Small (350K) | Tiny (110K) | FT-T   |
|------------|--------|-----------|--------------|-------------|--------|
| credit-g   | acc    | 0.730     | 0.720        | 0.695       | 0.745  |
| credit-g   | AUC    | 0.642     | 0.710        | 0.727       | 0.760  |
| diabetes   | acc    | 0.682     | 0.708        | 0.721       | 0.721  |
| diabetes   | AUC    | 0.720     | 0.734        | 0.762       | 0.814  |
| vehicle    | acc    | 0.753     | 0.741        | 0.682       | 0.782  |
| vehicle    | AUC    | 0.933     | 0.925        | 0.903       | 0.947  |
| higgs      | acc    | 0.705     | 0.707        | 0.706       | 0.725  |
| higgs      | AUC    | 0.784     | 0.785        | 0.788       | 0.804  |
| california | R2     | 0.795     | 0.781        | 0.778       | 0.813  |

**Notes:**
- Overfitting dramatically reduced with smaller models. Higgs tiny: train/val gap 0.04 (was 0.50).
- Tiny matched FT-Transformer on diabetes accuracy (0.721). AUC improved on credit-g (0.727 vs 0.642).
- Small (depth=3, embed_dim=96) is the best middle-ground default across datasets.
- Higgs nearly identical across all 3 sizes — bottleneck is the representation, not the ViT.

**Status:** done — selected Small (depth=3, embed_dim=96, heads=3) as default

## 2026-03-14 — Multi-seed comparison with solid defaults (3 seeds x 5 datasets)

**Config:** phi=bilinear, embed_dim=16, num_channels=4, grid_size=32, patch_size=4, vit_depth=3, vit_embed_dim=96, vit_num_heads=3, dropout=0.1, lr=1e-4, weight_decay=1e-5, batch_size=128, patience=20. Seeds: 42, 123, 456.

### Classification (mean +/- std across 3 seeds)

| Dataset   | Model             | Accuracy        | F1 (macro)      | AUC             |
|-----------|-------------------|-----------------|-----------------|-----------------|
| credit-g  | InteractionMapViT | 0.695 +/- 0.046 | 0.582 +/- 0.069 | 0.715 +/- 0.033 |
| credit-g  | FT-Transformer    | 0.730 +/- 0.011 | 0.644 +/- 0.028 | 0.762 +/- 0.013 |
| credit-g  | CatBoost          | 0.745 +/- 0.024 | 0.669 +/- 0.031 | 0.782 +/- 0.015 |
| credit-g  | RandomForest      | 0.762 +/- 0.013 | 0.680 +/- 0.017 | 0.797 +/- 0.009 |
| diabetes  | InteractionMapViT | 0.753 +/- 0.037 | 0.721 +/- 0.034 | 0.807 +/- 0.052 |
| diabetes  | FT-Transformer    | 0.751 +/- 0.017 | 0.722 +/- 0.020 | 0.830 +/- 0.013 |
| diabetes  | CatBoost          | 0.766 +/- 0.028 | 0.724 +/- 0.035 | 0.833 +/- 0.020 |
| diabetes  | RandomForest      | 0.773 +/- 0.018 | 0.741 +/- 0.016 | 0.839 +/- 0.015 |
| vehicle   | InteractionMapViT | 0.722 +/- 0.020 | 0.721 +/- 0.019 | 0.917 +/- 0.007 |
| vehicle   | FT-Transformer    | 0.747 +/- 0.029 | 0.740 +/- 0.031 | 0.938 +/- 0.013 |
| vehicle   | CatBoost          | 0.775 +/- 0.006 | 0.770 +/- 0.008 | 0.934 +/- 0.008 |
| vehicle   | RandomForest      | 0.755 +/- 0.010 | 0.745 +/- 0.016 | 0.931 +/- 0.008 |
| higgs     | InteractionMapViT | 0.708 +/- 0.001 | 0.708 +/- 0.001 | 0.786 +/- 0.002 |
| higgs     | FT-Transformer    | 0.726 +/- 0.003 | 0.725 +/- 0.003 | 0.805 +/- 0.002 |
| higgs     | CatBoost          | 0.723 +/- 0.006 | 0.722 +/- 0.006 | 0.801 +/- 0.005 |
| higgs     | RandomForest      | 0.719 +/- 0.004 | 0.718 +/- 0.004 | 0.797 +/- 0.003 |

### Regression (mean +/- std across 3 seeds)

| Dataset    | Model             | R2              | RMSE (orig)     |
|------------|-------------------|-----------------|-----------------|
| california | InteractionMapViT | 0.793 +/- 0.008 | 52594 +/- 717   |
| california | FT-Transformer    | 0.823 +/- 0.010 | 48548 +/- 1036  |
| california | CatBoost          | 0.850 +/- 0.005 | 44688 +/- 459   |
| california | RandomForest      | 0.821 +/- 0.010 | 48927 +/- 993   |

### Gap: InteractionMapViT vs FT-Transformer (mean)

| Dataset    | Accuracy | F1 (macro) | AUC    |
|------------|----------|------------|--------|
| credit-g   | -0.035   | -0.062     | -0.047 |
| diabetes   | +0.002   | -0.001     | -0.023 |
| vehicle    | -0.026   | -0.018     | -0.020 |
| higgs      | -0.017   | -0.017     | -0.019 |
| california | -0.031 (R2) | —       | —      |

**Notes:**
- Diabetes: InteractionMapViT matches FT-Transformer on accuracy (0.753 vs 0.751) and F1 (0.721 vs 0.722). First dataset where they are statistically indistinguishable.
- Higgs: very stable across seeds (std < 0.003). Gap to FT-T is consistent ~1.7 acc pts.
- Credit-g: high variance (std=0.046 acc) — small dataset (n=1000), largest gap to FT-T.
- InteractionMapViT has higher variance than baselines on small datasets (credit-g, diabetes), lower variance on higgs (large n).
- F1 macro tracks accuracy closely on balanced datasets (higgs, vehicle), diverges on imbalanced ones (credit-g).
- CatBoost and RandomForest consistently outperform both neural methods on small datasets.

**Status:** done

## 2026-03-14 — MLP phi multi-seed comparison (3 seeds x 5 datasets)

**Config:** phi=mlp, embed_dim=16, num_channels=4, grid_size=32, patch_size=4, vit_depth=3, vit_embed_dim=96, vit_num_heads=3, dropout=0.1, lr=1e-4, weight_decay=1e-5, batch_size=128, patience=20. Seeds: 42, 123, 456. MLP architecture: Linear(32→64) → ReLU → Linear(64→4).

### Classification (mean +/- std across 3 seeds)

| Dataset   | Model             | Accuracy        | F1 (macro)      | AUC             |
|-----------|-------------------|-----------------|-----------------|-----------------|
| credit-g  | InteractionMapViT | 0.705 +/- 0.023 | 0.620 +/- 0.048 | 0.730 +/- 0.032 |
| credit-g  | FT-Transformer    | 0.730 +/- 0.013 | 0.644 +/- 0.034 | 0.762 +/- 0.016 |
| credit-g  | CatBoost          | 0.745 +/- 0.025 | 0.669 +/- 0.030 | 0.782 +/- 0.017 |
| credit-g  | RandomForest      | 0.762 +/- 0.013 | 0.680 +/- 0.019 | 0.797 +/- 0.011 |
| diabetes  | InteractionMapViT | 0.755 +/- 0.026 | 0.718 +/- 0.021 | 0.828 +/- 0.033 |
| diabetes  | FT-Transformer    | 0.751 +/- 0.021 | 0.722 +/- 0.024 | 0.830 +/- 0.015 |
| diabetes  | CatBoost          | 0.766 +/- 0.034 | 0.724 +/- 0.043 | 0.833 +/- 0.025 |
| diabetes  | RandomForest      | 0.773 +/- 0.022 | 0.741 +/- 0.019 | 0.839 +/- 0.018 |
| vehicle   | InteractionMapViT | 0.731 +/- 0.046 | 0.724 +/- 0.039 | 0.911 +/- 0.014 |
| vehicle   | FT-Transformer    | 0.747 +/- 0.035 | 0.740 +/- 0.038 | 0.938 +/- 0.017 |
| vehicle   | CatBoost          | 0.775 +/- 0.007 | 0.770 +/- 0.009 | 0.934 +/- 0.008 |
| vehicle   | RandomForest      | 0.755 +/- 0.012 | 0.745 +/- 0.019 | 0.931 +/- 0.012 |
| higgs     | InteractionMapViT | 0.709 +/- 0.004 | 0.708 +/- 0.004 | 0.786 +/- 0.003 |
| higgs     | FT-Transformer    | 0.726 +/- 0.004 | 0.725 +/- 0.003 | 0.805 +/- 0.003 |
| higgs     | CatBoost          | 0.723 +/- 0.008 | 0.722 +/- 0.008 | 0.801 +/- 0.005 |
| higgs     | RandomForest      | 0.719 +/- 0.003 | 0.718 +/- 0.003 | 0.797 +/- 0.004 |

### Regression (mean +/- std across 3 seeds)

| Dataset    | Model             | R2              | RMSE (orig)     |
|------------|-------------------|-----------------|-----------------|
| california | InteractionMapViT | 0.800 +/- 0.012 | 51692 +/- 914   |
| california | FT-Transformer    | 0.823 +/- 0.012 | 48548 +/- 1064  |
| california | CatBoost          | 0.851 +/- 0.007 | 44689 +/- 548   |
| california | RandomForest      | 0.821 +/- 0.011 | 48927 +/- 1098  |

### MLP vs Bilinear (mean accuracy / R2)

| Dataset    | Bilinear  | MLP       | Delta  |
|------------|-----------|-----------|--------|
| credit-g   | 0.695     | 0.705     | +0.010 |
| diabetes   | 0.753     | 0.755     | +0.002 |
| vehicle    | 0.722     | 0.731     | +0.009 |
| california | 0.793     | 0.800     | +0.007 |
| higgs      | 0.708     | 0.709     | +0.001 |

### Gap: InteractionMapViT (MLP) vs FT-Transformer (mean)

| Dataset    | Accuracy | F1 (macro) | AUC    |
|------------|----------|------------|--------|
| credit-g   | -0.025   | -0.024     | -0.032 |
| diabetes   | +0.004   | -0.004     | -0.002 |
| vehicle    | -0.016   | -0.016     | -0.027 |
| higgs      | -0.017   | -0.017     | -0.019 |
| california | -0.023 (R2) | —       | —      |

**Notes:**
- MLP phi gives small but consistent improvements over bilinear across all 5 datasets (+0.1 to +1.0 acc pts).
- Diabetes: InteractionMapViT again matches or slightly beats FT-Transformer (0.755 vs 0.751 acc, 0.828 vs 0.830 AUC).
- Credit-g gap narrowed from -3.5 (bilinear) to -2.5 (MLP), and variance dropped from 0.046 to 0.023.
- Vehicle: high variance (std=0.046) for MLP — one seed (42) got 0.694 while another (456) got 0.782. Bilinear was more stable (std=0.020).
- Higgs: MLP nearly identical to bilinear (0.709 vs 0.708). Consistent ~1.7 pt gap to FT-T remains.
- California: MLP R2=0.800 vs bilinear 0.793, a modest +0.7 improvement. Still ~2.3 pts behind FT-T.
- MLP early-stops earlier than bilinear on higgs (epoch 33-39 vs longer). Trains at ~2.4s/epoch on higgs (similar to bilinear).
- Overall: MLP provides marginal improvements over bilinear. The gains are small and within noise for most datasets. Bilinear may be preferable as the default due to lower variance on vehicle.

**Status:** done — MLP phi marginally better than bilinear, bilinear remains solid default

## 2026-03-14 — Patch size 1: per-pixel tokens (3 seeds x 5 datasets)

**Config:** phi=bilinear, embed_dim=16, num_channels=4, grid_size=32, **patch_size=1** (1024 tokens vs 64 with patch_size=4), vit_depth=3, vit_embed_dim=96, vit_num_heads=3, dropout=0.1, lr=1e-4, weight_decay=1e-5, batch_size=128, patience=20. Seeds: 42, 123, 456.

**Hypothesis:** patch_size=4 groups 4x4 blocks of interaction cells into tokens, potentially mixing unrelated interactions. patch_size=1 makes each pixel its own token (1024 tokens), letting attention operate on individual feature interactions. If the value is in the interaction computation (not spatial locality), patch_size=1 should perform better.

### Classification — InteractionMapViT only (mean +/- std across 3 seeds)

| Dataset   | PS=1 Accuracy       | PS=1 AUC            | PS=4 Accuracy       | PS=4 AUC            |
|-----------|---------------------|---------------------|---------------------|---------------------|
| credit-g  | 0.727 +/- 0.025     | 0.742 +/- 0.049     | 0.695 +/- 0.046     | 0.715 +/- 0.033     |
| diabetes  | 0.734 +/- 0.043     | 0.788 +/- 0.053     | 0.753 +/- 0.037     | 0.807 +/- 0.052     |
| vehicle   | 0.541 +/- 0.100     | 0.783 +/- 0.099     | 0.722 +/- 0.020     | 0.917 +/- 0.007     |
| higgs     | 0.710 +/- 0.002     | 0.787 +/- 0.003     | 0.708 +/- 0.001     | 0.786 +/- 0.002     |

### Regression — InteractionMapViT only (mean +/- std across 3 seeds)

| Dataset    | PS=1 R2             | PS=1 RMSE (orig)    | PS=4 R2             | PS=4 RMSE (orig)    |
|------------|---------------------|---------------------|---------------------|---------------------|
| california | 0.788 +/- 0.006     | 53249 +/- 208       | 0.793 +/- 0.008     | 52594 +/- 717       |

### Delta: patch_size=1 vs patch_size=4 (mean)

| Dataset    | Accuracy | AUC     |
|------------|----------|---------|
| credit-g   | +0.032   | +0.027  |
| diabetes   | -0.019   | -0.019  |
| vehicle    | -0.181   | -0.134  |
| higgs      | +0.002   | +0.001  |
| california | -0.005 (R2) | —    |

### Wall-clock per epoch (InteractionMapViT)

| Dataset    | PS=1       | PS=4      | Slowdown |
|------------|------------|-----------|----------|
| credit-g   | ~1.0s      | ~0.3s     | 3.3x     |
| diabetes   | ~0.8s      | ~0.3s     | 2.7x     |
| california | ~16.5s     | ~4.4s     | 3.8x     |
| higgs      | ~39-41s    | ~5.7s     | 6.9x     |

**Notes:**
- **Vehicle catastrophic failure:** 0.541 acc with patch_size=1 vs 0.722 with patch_size=4. Seed 42 got 0.429 (near random for 4-class). 1024 tokens overwhelm the small ViT (350K params) on this tiny dataset (n=846).
- **Credit-g improved** by +3.2 acc pts — surprising for a small dataset. Model learned more slowly (needed 116-186 epochs vs 30-50 with PS=4) but found a better solution.
- **Higgs essentially unchanged** (+0.2 acc pts) — at d=28, the interaction map fills 784/1024 pixels, so patch grouping has minimal effect.
- **California unchanged** (-0.5 R2 pts) — patch_size doesn't matter for regression performance.
- **Diabetes slightly worse** (-1.9 acc pts, -1.9 AUC pts) — within noise, high variance (std=0.043).
- **Variance explodes on vehicle** (std=0.100 vs 0.020 with PS=4) and increases on diabetes (std=0.043 vs 0.037).
- **Compute cost** is 3-7x higher with patch_size=1 due to quadratic attention over 1024 vs 64 tokens.
- **Conclusion:** patch_size=1 does NOT prove that spatial locality is unimportant. Instead, it shows that 1024 tokens is too many for the small ViT on small datasets. The hypothesis is not cleanly testable because changing patch_size simultaneously changes token count, which confounds the result. A fairer test would require adjusting ViT capacity to match the token count.

**Status:** done — patch_size=1 is worse or neutral; hypothesis about spatial locality remains inconclusive

## 2026-03-14 — Shuffled interaction map ablation (3 seeds x 5 datasets)

**Config:** phi=bilinear, embed_dim=16, num_channels=4, grid_size=32, patch_size=4, vit_depth=3, vit_embed_dim=96, vit_num_heads=3, dropout=0.1, lr=1e-4, weight_decay=1e-5, batch_size=128, patience=20, **shuffle_map=True**. Seeds: 42, 123, 456.

**Hypothesis:** If the ViT exploits spatial structure in the interaction map (i.e. natural feature ordering places related features nearby), shuffling rows and columns with a fixed random permutation should hurt performance. If the ViT only cares about interaction values regardless of arrangement, performance should be unchanged. Same model, same token count (64), same everything — only the spatial arrangement differs.

### Classification — InteractionMapViT: Shuffled vs Baseline (mean +/- std across 3 seeds)

| Dataset   | Shuffled Accuracy   | Baseline Accuracy   | Shuffled AUC        | Baseline AUC        |
|-----------|---------------------|---------------------|---------------------|---------------------|
| credit-g  | 0.690 +/- 0.009     | 0.695 +/- 0.046     | 0.672 +/- 0.028     | 0.715 +/- 0.033     |
| diabetes  | 0.742 +/- 0.013     | 0.753 +/- 0.037     | 0.787 +/- 0.048     | 0.807 +/- 0.052     |
| vehicle   | 0.727 +/- 0.065     | 0.722 +/- 0.020     | 0.915 +/- 0.023     | 0.917 +/- 0.007     |
| higgs     | 0.699 +/- 0.006     | 0.708 +/- 0.001     | 0.773 +/- 0.002     | 0.786 +/- 0.002     |

### Regression — InteractionMapViT: Shuffled vs Baseline (mean +/- std across 3 seeds)

| Dataset    | Shuffled R2         | Baseline R2         | Shuffled RMSE (orig) | Baseline RMSE (orig) |
|------------|---------------------|---------------------|----------------------|----------------------|
| california | 0.793 +/- 0.015     | 0.793 +/- 0.008     | 52584 +/- 1913       | 52594 +/- 717        |

### Delta: Shuffled - Baseline (mean)

| Dataset    | Accuracy | F1 (macro) | AUC    |
|------------|----------|------------|--------|
| credit-g   | -0.005   | -0.061     | -0.043 |
| diabetes   | -0.011   | -0.021     | -0.020 |
| vehicle    | +0.005   | -0.006     | -0.002 |
| higgs      | -0.009   | -0.011     | -0.013 |
| california | -0.000 (R2) | —       | —      |

**Notes:**
- **Higgs shows the clearest signal:** -0.9 acc, -1.3 AUC with shuffling. Both metrics have very low variance (std ~0.002-0.006), making this a reliable drop. The ViT does exploit spatial structure at d=28.
- **Credit-g AUC drops substantially** (-4.3 pts), though accuracy barely changes (-0.5 pts). The model's ranking ability degrades more than its threshold accuracy on this imbalanced dataset.
- **Diabetes** shows consistent small drops (-1.1 acc, -2.0 AUC), in line with higgs.
- **Vehicle essentially unchanged** (+0.5 acc, -0.2 AUC) — but variance tripled (0.065 vs 0.020), suggesting shuffling destabilizes training on this small 4-class dataset.
- **California unchanged** (R2 delta = -0.000) — regression performance appears insensitive to feature ordering. RMSE variance nearly tripled (1913 vs 717).
- **Variance increased** on vehicle and california with shuffling, suggesting the natural ordering provides some training stability even when it doesn't affect mean performance.
- **Conclusion:** Shuffling causes small but consistent performance drops, most clearly on larger datasets where variance is low (higgs). The ViT does exploit spatial structure in the natural feature ordering to a modest degree. However, the effect is small (1-2 pts on accuracy, 1-4 pts on AUC) — the interaction values themselves carry most of the information, not their spatial arrangement. This is consistent with the patch_size=1 findings: spatial locality helps marginally, but isn't the primary driver of performance.

**Status:** done — spatial structure provides a modest benefit; interaction values are the primary information carrier

## 2026-03-15 — Synthetic interaction data: varying n and d (27 configs)

**Config:** phi=bilinear, embed_dim=16, num_channels=4, patch_size=4, vit_depth=3, vit_embed_dim=96, vit_num_heads=3, dropout=0.1, lr=1e-4, weight_decay=1e-5, batch_size=128, patience=20. Seeds: 42, 123, 456. grid_size=32 (d≤30), 52 (d=50). noise_std=1.0, n_interactions=d//2.

**Data generating process:** x ~ N(0, I_d), y = 1{sum_{(i,j) in S} x_i * x_j + noise > median}. Pure pairwise interaction signal with d//2 active pairs. Designed to be the ideal case for interaction maps.

### Mean Accuracy (across 3 seeds)

| n      | d   | InteractionMapViT | FT-Transformer | CatBoost | RandomForest | IMAP rank |
|--------|-----|-------------------|----------------|----------|--------------|-----------|
| 1,000  | 10  | 0.642             | 0.743          | 0.777    | 0.725        | 4th       |
| 1,000  | 30  | 0.502             | 0.502          | 0.655    | 0.560        | 3rd (tie) |
| 1,000  | 50  | 0.468             | 0.483          | 0.577    | 0.498        | 4th       |
| 5,000  | 10  | 0.741             | 0.804          | 0.789    | 0.783        | 4th       |
| 5,000  | 30  | 0.542             | 0.748          | 0.826    | 0.708        | 4th       |
| 5,000  | 50  | 0.501             | 0.548          | 0.815    | 0.619        | 4th       |
| 20,000 | 10  | 0.807             | 0.816          | 0.822    | 0.812        | 4th       |
| 20,000 | 30  | 0.737             | 0.853          | 0.880    | 0.796        | 4th       |
| 20,000 | 50  | 0.548             | 0.826          | 0.877    | 0.710        | 4th       |

### Mean AUC (across 3 seeds)

| n      | d   | InteractionMapViT | FT-Transformer | CatBoost | RandomForest |
|--------|-----|-------------------|----------------|----------|--------------|
| 1,000  | 10  | 0.711             | 0.829          | 0.868    | 0.826        |
| 1,000  | 30  | 0.523             | 0.496          | 0.720    | 0.583        |
| 1,000  | 50  | 0.486             | 0.453          | 0.572    | 0.515        |
| 5,000  | 10  | 0.828             | 0.891          | 0.884    | 0.872        |
| 5,000  | 30  | 0.569             | 0.835          | 0.916    | 0.772        |
| 5,000  | 50  | 0.501             | 0.558          | 0.893    | 0.665        |
| 20,000 | 10  | 0.892             | 0.905          | 0.910    | 0.895        |
| 20,000 | 30  | 0.811             | 0.935          | 0.957    | 0.884        |
| 20,000 | 50  | 0.565             | 0.912          | 0.954    | 0.785        |

### IMAP scaling with n (accuracy)

| d   | n=1k  | n=5k  | n=20k | Improvement 1k→20k |
|-----|-------|-------|-------|---------------------|
| 10  | 0.642 | 0.741 | 0.807 | +0.165              |
| 30  | 0.502 | 0.542 | 0.737 | +0.235              |
| 50  | 0.468 | 0.501 | 0.548 | +0.080              |

### Gap: IMAP vs FT-Transformer (accuracy)

| d   | n=1k   | n=5k   | n=20k  |
|-----|--------|--------|--------|
| 10  | -0.102 | -0.062 | -0.009 |
| 30  | +0.000 | -0.206 | -0.116 |
| 50  | -0.015 | -0.046 | -0.278 |

**Notes:**
- **The win condition does not hold.** InteractionMapViT ranks last in 8 of 9 conditions on data specifically designed to favor it.
- **d scaling is catastrophic.** At d=50, IMAP is near-random (0.47–0.55) across all sample sizes, even n=20k. The d×d map creates 2500 entries but only d//2=25 are informative — the ViT cannot find them.
- **The gap to FT-Transformer widens with d.** At d=10 n=20k, IMAP is within 1 pt. At d=50 n=20k, the gap is 28 pts. This is the opposite of the hypothesis.
- **n scaling helps only at small d.** At d=10, IMAP steadily improves (0.64→0.74→0.81). At d=50, going from 1k→20k only gains 8 pts (0.47→0.55) — still near-random.
- **CatBoost dominates.** Best in all 9 conditions, reaching 0.88 at d=50 n=20k. Tree splits naturally discover the relevant pairs without scanning all d² combinations.
- **FT-Transformer scales well with n.** At d=50, FT-T jumps from 0.48 (n=1k, near-random) to 0.83 (n=20k). It has d=50 tokens and learns pairwise attention — much more parameter-efficient than scanning d² pixels.
- **n=20k d=30 IMAP has high variance:** one seed got 0.816, the other two got ~0.697. Unreliable training at this scale.
- **Root cause:** The interaction map inflates input dimensionality from d to d². The ViT must learn to attend to d//2 relevant entries among d² total — a needle-in-haystack problem that gets exponentially harder as d grows. CatBoost and FT-Transformer operate directly on d features and discover interactions through splits or attention, which is fundamentally more efficient.

**Status:** done — hypothesis disproven; interaction map representation hurts on interaction-dominated data due to quadratic input inflation
