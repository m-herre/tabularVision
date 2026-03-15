"""Multi-seed full comparison: InteractionMapViT vs baselines.

Runs full_comparison logic across 5 datasets x 3 seeds = 15 configs.
Uses SLURM array via --task_id.

Usage:
    SCRIPT=experiments/multi_seed_comparison.py \
    ARGS="" \
    sbatch --array=0-14%4 experiments/submit_parallel.sh
"""

import sys

# (dataset, seed) pairs — 5 datasets x 3 seeds
CONFIGS = [
    ("credit-g", 42), ("credit-g", 123), ("credit-g", 456),
    ("diabetes", 42), ("diabetes", 123), ("diabetes", 456),
    ("vehicle", 42), ("vehicle", 123), ("vehicle", 456),
    ("california", 42), ("california", 123), ("california", 456),
    ("higgs", 42), ("higgs", 123), ("higgs", 456),
]

# Inject the right --dataset and --seed, then delegate to full_comparison
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--task_id", type=int, required=True)
    args, remaining = parser.parse_known_args()

    if args.task_id < 0 or args.task_id >= len(CONFIGS):
        raise ValueError(f"task_id must be 0-{len(CONFIGS)-1}, got {args.task_id}")

    dataset, seed = CONFIGS[args.task_id]
    print(f"Multi-seed config: task_id={args.task_id} -> dataset={dataset}, seed={seed}")

    # Replace sys.argv so full_comparison.parse_args() picks up the right values
    sys.argv = [
        "full_comparison.py",
        "--dataset", dataset,
        "--seed", str(seed),
        "--task_id", "-1",  # disable DATASETS_ORDERED lookup
    ] + remaining

    from experiments.full_comparison import main
    main()
