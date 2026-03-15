# experiments/

Self-contained experiment scripts and SLURM submit helpers.

Each experiment is a standalone Python script. Never create per-experiment
SLURM submit scripts — use the two reusable submit scripts below.

## Files

| File                              | Purpose                                                        |
|-----------------------------------|----------------------------------------------------------------|
| `submit.sh`                       | Reusable SLURM submit script for single jobs (1 GPU)           |
| `submit_parallel.sh`              | Reusable SLURM submit script for array jobs / sweeps (max 4 concurrent, 4 GPUs total) |
| `interaction_map_experiment.py`   | InteractionMapViT training and evaluation on a single dataset  |
| `baselines_experiment.py`         | CatBoost + Random Forest + FT-Transformer baselines on a single dataset |
| `full_comparison.py`              | Full comparison: InteractionMapViT vs all baselines, supports SLURM array for dataset sweep |
| `regularization_sweep.py`         | Dropout/weight_decay sweep for InteractionMapViT only, supports SLURM array over configs |
| `vit_size_sweep.py`               | ViT depth/embed_dim sweep for InteractionMapViT only, supports SLURM array over configs |
| `multi_seed_comparison.py`        | Full comparison across 5 datasets x 3 seeds (15 configs), delegates to full_comparison.py |
| `synthetic_interaction.py`        | Synthetic interaction experiment: all models on data with known pairwise interactions, varies n x d x seeds (27 configs) |

## Usage

```bash
# Single job
SCRIPT=experiments/my_experiment.py ARGS="--dataset credit-g --seed 42" sbatch experiments/submit.sh

# Sweep (array, max 4 concurrent)
SCRIPT=experiments/my_experiment.py ARGS="--dataset credit-g" sbatch experiments/submit_parallel.sh
```
