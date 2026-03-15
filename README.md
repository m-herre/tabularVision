# Tabular Vision: Interaction Maps for Vision Transformers on Tabular Data

A research project exploring whether encoding tabular data as spatial interaction maps enables Vision Transformers (ViTs) to capture feature relationships better than standard tabular deep learning methods.

<p align="center"> <img src="workflow.png" alt="Workflow" width="900" /> </p>

**TL;DR:** The hypothesis was disproven. Interaction map ViTs consistently underperform FT-Transformers and tree-based methods, with the gap widening as feature dimensionality increases.

## Research Idea

Tabular data lacks the spatial structure that makes CNNs and ViTs effective on images. This project tests whether constructing explicit pairwise feature interaction maps — 2D matrices where entry `(i, j) = phi(x_i, x_j)` — and feeding them to a ViT can improve performance over flat-token tabular transformers.

**Pipeline:**
```
tabular row (d features)
    -> feature embeddings
    -> pairwise interaction map (d x d x C)
    -> zero-pad to fixed grid (G x G x C)
    -> Vision Transformer
    -> prediction
```

**Interaction functions (phi) tested:**
- Elementwise product: `x_i * x_j`
- Bilinear: `embed_i^T W_k embed_j` (multi-channel)
- MLP: `MLP(concat(embed_i, embed_j))`

## Results Summary

### Real-World Datasets (OpenML, 3 seeds, bilinear phi)

Best configuration: `phi=bilinear, embed_dim=16, num_channels=4, vit_depth=3, vit_embed_dim=96`

**Classification (mean accuracy across seeds 42, 123, 456):**

| Dataset   | d  | n     | InteractionMapViT | FT-Transformer | CatBoost | RandomForest |
|-----------|----|-------|--------------------|----------------|----------|--------------|
| credit-g  | 20 | 1,000 | 0.695              | 0.730          | 0.745    | 0.762        |
| diabetes  | 8  | 768   | 0.753              | 0.751          | 0.766    | 0.773        |
| vehicle   | 18 | 846   | 0.722              | 0.747          | 0.775    | 0.755        |
| higgs     | 28 | 50k   | 0.708              | 0.726          | 0.723    | 0.719        |

**Regression (mean R2):**

| Dataset    | d | n     | InteractionMapViT | FT-Transformer | CatBoost | RandomForest |
|------------|---|-------|--------------------|----------------|----------|--------------|
| california | 8 | 20.6k | 0.793              | 0.823          | 0.850    | 0.821        |

The InteractionMapViT trails FT-Transformer by 1.5-3.5 accuracy points on most datasets. It matches FT-Transformer only on diabetes (d=8, the smallest feature space).

### Synthetic Interaction Data (designed to favor interaction maps)

Data with pure pairwise interaction signal: `y = 1{sum of x_i * x_j pairs + noise > median}`.

| n      | d   | InteractionMapViT | FT-Transformer | CatBoost |
|--------|-----|--------------------|----------------|----------|
| 20,000 | 10  | 0.807              | 0.816          | 0.822    |
| 20,000 | 30  | 0.737              | 0.853          | 0.880    |
| 20,000 | 50  | 0.548              | 0.826          | 0.877    |

InteractionMapViT ranked last in 8 of 9 conditions — even on data specifically designed to contain only pairwise interactions.

### Key Findings

1. **Quadratic input inflation is the core problem.** The interaction map expands d features into d^2 pixels. The ViT must find the informative interactions (a needle-in-a-haystack problem that worsens with d).
2. **Bilinear phi was a large improvement over elementwise product** (+3-10 accuracy points), validating that richer interaction functions matter.
3. **Smaller ViTs reduced overfitting** but did not close the gap to FT-Transformer.
4. **Spatial structure provides a modest benefit.** Shuffling the interaction map hurt performance by 1-2 accuracy points on larger datasets, confirming the ViT does exploit spatial locality — but the effect is small.
5. **The gap to FT-Transformer widens with d**, which is the opposite of what the hypothesis predicted.

See [`docs/experiment_log.md`](docs/experiment_log.md) for full results and [`docs/decisions.md`](docs/decisions.md) for architectural decisions.

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/tabularVision.git
cd tabularVision

# Create a conda environment (recommended)
conda create -n tabularvision python=3.11 -y
conda activate tabularvision

# Install dependencies
pip install -r requirements.txt
```

### Requirements

- Python 3.11+
- PyTorch >= 2.0
- CUDA-capable GPU (recommended for training)
- See [`requirements.txt`](requirements.txt) for full dependency list

## Usage

### Running Experiments Locally

All experiment scripts are in `experiments/` and accept CLI arguments:

```bash
# Set PYTHONPATH so src/ is importable
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# Full comparison on a single dataset
python experiments/full_comparison.py \
    --dataset credit-g \
    --seed 42 \
    --phi bilinear \
    --embed_dim 16 \
    --num_channels 4

# Multi-seed comparison (runs 3 seeds)
python experiments/multi_seed_comparison.py \
    --dataset diabetes \
    --phi bilinear \
    --embed_dim 16 \
    --num_channels 4

# Synthetic interaction data experiment
python experiments/synthetic_interaction.py \
    --n_samples 5000 \
    --n_features 10 \
    --seed 42
```

### Running Tests

```bash
pytest tests/ -v
```

Tests cover data pipeline sanity checks and model/encoder output shapes — not training loops.

## Project Structure

```
tabularVision/
├── README.md
├── requirements.txt
├── configs/               # Experiment configs
├── data/                  # Raw + preprocessed datasets (gitignored)
├── src/
│   ├── data/              # Dataset loading, OpenML fetching, preprocessing
│   │   ├── datasets.py    # load_dataset(), DATASET_REGISTRY
│   │   ├── torch_datasets.py  # DataLoader creation
│   │   └── synthetic.py   # Synthetic interaction data generation
│   ├── encoding/
│   │   └── interaction_map.py  # InteractionMapEncoder (phi functions)
│   ├── models/
│   │   ├── interaction_map_vit.py  # InteractionMapViT (encoder + ViT)
│   │   └── baselines.py   # CatBoost, RandomForest, FT-Transformer wrappers
│   ├── training/
│   │   ├── trainer.py      # Training loop with early stopping
│   │   └── evaluate.py     # Metrics (accuracy, AUC, F1, R2, RMSE)
│   └── utils/              # Logging and reproducibility helpers
├── experiments/            # Self-contained experiment scripts
│   ├── full_comparison.py  # InteractionMapViT vs all baselines
│   ├── multi_seed_comparison.py
│   ├── vit_size_sweep.py
│   ├── regularization_sweep.py
│   └── synthetic_interaction.py
├── tests/                  # Shape tests and data pipeline checks
├── notebooks/              # Exploration only (no results)
└── docs/
    ├── research_idea.md    # Full research proposal
    ├── experiment_log.md   # All experiment results
    └── decisions.md        # Architectural decisions
```

## Datasets

Uses OpenML for dataset fetching. Datasets are downloaded automatically on first run.

| Dataset    | OpenML ID | Features | Samples | Task           |
|------------|-----------|----------|---------|----------------|
| credit-g   | 31        | 20       | 1,000   | Classification |
| diabetes   | 37        | 8        | 768     | Classification |
| vehicle    | 54        | 18       | 846     | Classification |
| california | 44977     | 8        | 20,640  | Regression     |
| higgs      | 23512     | 28       | 50,000  | Classification |

## Experiment Tracking

Results are logged to [Weights & Biases](https://wandb.ai) (if configured) and always appended to `docs/experiment_log.md`.

To use wandb, set your API key:

```bash
wandb login
```

Or disable it:

```bash
wandb disabled
```

## License

This project is released for research and educational purposes.
