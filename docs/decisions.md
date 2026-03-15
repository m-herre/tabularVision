# Architectural Decisions

## 1. timm over torchvision for ViT

**Decision:** Use `timm.models.VisionTransformer` instead of `torchvision.models.VisionTransformer`.

**Why:** Interaction maps are tiny (8x8 to 28x28) while torchvision's ViT is locked to preset configurations (224x224 input). `timm` accepts arbitrary `img_size` and `patch_size`, letting us configure `img_size=32, patch_size=4` directly without interpolation.

## 2. Zero-pad interaction maps to fixed grid size

**Decision:** Pad the d x d interaction map to a fixed G x G grid (default G=32) with zeros, rather than interpolating up to 224x224.

**Why:** Interpolation would create artifacts and waste compute on redundant information. Zero-padding preserves the original interaction structure and keeps the ViT input consistent across datasets with different feature counts. G=32 with patch_size=4 gives 64 tokens — computationally efficient.

## 3. argparse over Hydra for config management

**Decision:** Use simple `argparse` in each experiment script rather than Hydra.

**Why:** This is a POC with a small number of experiments. Hydra adds complexity (config directory structure, overrides syntax, multirun) that is overkill here. argparse keeps experiment scripts self-contained and readable.

## 4. rtdl-revisiting-models for FT-Transformer baseline

**Decision:** Use the `rtdl-revisiting-models` package for the FT-Transformer baseline.

**Why:** This is the official implementation from the FT-Transformer authors (Gorishniy et al.), ensuring a fair comparison against a known-good implementation. Fallback: if the package has compatibility issues, implement a minimal FT-Transformer (~100 lines) from the paper spec.

## 5. Standardize regression targets before training

**Decision:** Fit a `StandardScaler` on train regression targets (y), transform val/test targets, and pass the scaler through for original-scale metric reporting.

**Why:** Raw regression targets (e.g. California house prices in the 100k range) cause MSE loss to explode, making neural models untrainable (R2 ~ -3.2). Standardizing to zero-mean/unit-variance brings loss into a stable range. The scaler is returned from `load_dataset()` so `evaluate` functions can report RMSE in original units.

## 6. BatchNorm2d on interaction maps before padding

**Decision:** Apply `nn.BatchNorm2d` to the interaction map output before zero-padding to grid size.

**Why:** Bilinear interaction maps at higher dimensionality (d=28, higgs) produced NaN values from epoch 1 due to unconstrained output scale. BatchNorm normalizes the map values, stabilizing ViT input. Applied before padding so that batch statistics aren't diluted by zeros. Also improved bilinear weight initialization from `* 0.01` to `* (1/embed_dim)`.

## 7. Drop rows with NaN features in data pipeline

**Decision:** Filter out rows where any feature column has NaN, not just rows with missing targets.

**Why:** The higgs dataset (OpenML 23512) has 1 row with NaN across 8 columns. StandardScaler propagates NaN through all computed statistics, causing the entire dataset to become NaN after preprocessing.
