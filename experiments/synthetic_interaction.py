"""Synthetic interaction experiment: InteractionMapViT vs baselines on data
with known pairwise feature interactions.

Varies n (1k, 5k, 20k) and d (10, 30, 50) across 3 seeds = 27 configs.

Usage:
    SCRIPT=experiments/synthetic_interaction.py \
    ARGS="" \
    sbatch --array=0-26%4 experiments/submit_parallel.sh
"""

import argparse

import torch

from src.data.synthetic import generate_synthetic_interaction_data
from src.data.torch_datasets import get_dataloaders
from src.models.baselines import (
    CatBoostBaseline,
    FTTransformerBaseline,
    RandomForestBaseline,
)
from src.models.interaction_map_vit import InteractionMapViT
from src.training.evaluate import evaluate_pytorch_model, evaluate_sklearn_model
from src.training.trainer import Trainer
from src.utils.logging import finish_wandb, init_wandb, log_metrics
from src.utils.seed import set_seed

# 3 n x 3 d x 3 seeds = 27 configs
CONFIGS = [
    (n, d, seed)
    for n in [1000, 5000, 20000]
    for d in [10, 30, 50]
    for seed in [42, 123, 456]
]


def parse_args():
    parser = argparse.ArgumentParser(description="Synthetic interaction experiment")
    parser.add_argument("--task_id", type=int, required=True)

    # InteractionMap ViT
    parser.add_argument("--phi", type=str, default="bilinear",
                        choices=["elementwise_product", "cosine_similarity", "bilinear", "mlp"])
    parser.add_argument("--num_channels", type=int, default=4)
    parser.add_argument("--embed_dim", type=int, default=16)
    parser.add_argument("--patch_size", type=int, default=4)
    parser.add_argument("--vit_embed_dim", type=int, default=96)
    parser.add_argument("--vit_depth", type=int, default=3)
    parser.add_argument("--vit_num_heads", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Synthetic data
    parser.add_argument("--noise_std", type=float, default=1.0)

    # Training
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--n_epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=4)

    # Logging
    parser.add_argument("--wandb_project", type=str, default="tabular-vit")

    return parser.parse_args()


def compute_grid_size(d, patch_size):
    """Smallest grid_size >= max(32, d) that is divisible by patch_size."""
    min_size = max(32, d)
    return ((min_size + patch_size - 1) // patch_size) * patch_size


def train_interaction_map_vit(data, args, grid_size, device):
    n_features = data["X_train"].shape[1]

    model = InteractionMapViT(
        n_features=n_features,
        n_classes=data["n_classes"],
        task_type=data["task_type"],
        grid_size=grid_size,
        patch_size=args.patch_size,
        phi=args.phi,
        num_channels=args.num_channels,
        embed_dim=args.embed_dim,
        vit_embed_dim=args.vit_embed_dim,
        vit_depth=args.vit_depth,
        vit_num_heads=args.vit_num_heads,
        dropout=args.dropout,
    )

    train_loader, val_loader, test_loader = get_dataloaders(
        data["X_train"], data["y_train"],
        data["X_val"], data["y_val"],
        data["X_test"], data["y_test"],
        batch_size=args.batch_size,
        task_type=data["task_type"],
        num_workers=args.num_workers,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.n_epochs
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        task_type=data["task_type"],
        device=device,
        n_classes=data["n_classes"],
        scheduler=scheduler,
    )
    trainer.fit(
        train_loader, val_loader, n_epochs=args.n_epochs, patience=args.patience
    )

    return evaluate_pytorch_model(
        model, test_loader, data["task_type"], device, data.get("y_scaler")
    )


def train_ft_transformer(data, args, device):
    n_features = data["X_train"].shape[1]

    model = FTTransformerBaseline(
        n_features=n_features,
        n_classes=data["n_classes"],
        task_type=data["task_type"],
    )

    train_loader, val_loader, test_loader = get_dataloaders(
        data["X_train"], data["y_train"],
        data["X_val"], data["y_val"],
        data["X_test"], data["y_test"],
        batch_size=args.batch_size,
        task_type=data["task_type"],
        num_workers=args.num_workers,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.n_epochs
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        task_type=data["task_type"],
        device=device,
        n_classes=data["n_classes"],
        scheduler=scheduler,
    )
    trainer.fit(
        train_loader, val_loader, n_epochs=args.n_epochs, patience=args.patience
    )

    return evaluate_pytorch_model(
        model, test_loader, data["task_type"], device, data.get("y_scaler")
    )


def main():
    args = parse_args()

    if args.task_id < 0 or args.task_id >= len(CONFIGS):
        raise ValueError(f"task_id must be 0-{len(CONFIGS)-1}, got {args.task_id}")

    n, d, seed = CONFIGS[args.task_id]
    grid_size = compute_grid_size(d, args.patch_size)

    print(f"Config: task_id={args.task_id}, n={n}, d={d}, seed={seed}, grid_size={grid_size}")

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    data = generate_synthetic_interaction_data(
        n=n, d=d, noise_std=args.noise_std, seed=seed
    )
    print(f"Interaction pairs ({len(data['interaction_pairs'])}): {data['interaction_pairs']}")
    print(f"Train: {data['X_train'].shape}, Val: {data['X_val'].shape}, Test: {data['X_test'].shape}")

    results = {}

    # 1. InteractionMapViT
    print("\n=== InteractionMapViT ===")
    set_seed(seed)
    config = {**vars(args), "model": "interaction_map_vit", "n": n, "d": d,
              "seed": seed, "grid_size": grid_size}
    init_wandb(
        args.wandb_project, config,
        run_name=f"imap_syn_n{n}_d{d}_s{seed}",
        tags=["synthetic", "interaction_map"],
    )
    results["InteractionMapViT"] = train_interaction_map_vit(data, args, grid_size, device)
    log_metrics({f"test/{k}": v for k, v in results["InteractionMapViT"].items()})
    finish_wandb()

    # 2. FT-Transformer
    print("\n=== FT-Transformer ===")
    set_seed(seed)
    config = {**vars(args), "model": "ft_transformer", "n": n, "d": d, "seed": seed}
    init_wandb(
        args.wandb_project, config,
        run_name=f"ftt_syn_n{n}_d{d}_s{seed}",
        tags=["synthetic", "ft_transformer"],
    )
    results["FT-Transformer"] = train_ft_transformer(data, args, device)
    log_metrics({f"test/{k}": v for k, v in results["FT-Transformer"].items()})
    finish_wandb()

    # 3. CatBoost
    print("\n=== CatBoost ===")
    set_seed(seed)
    config = {**vars(args), "model": "catboost", "n": n, "d": d, "seed": seed}
    init_wandb(
        args.wandb_project, config,
        run_name=f"catboost_syn_n{n}_d{d}_s{seed}",
        tags=["synthetic", "catboost"],
    )
    cb = CatBoostBaseline(task_type=data["task_type"], seed=seed)
    cb.fit(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
    results["CatBoost"] = evaluate_sklearn_model(
        cb, data["X_test"], data["y_test"], data["task_type"], data.get("y_scaler")
    )
    log_metrics({f"test/{k}": v for k, v in results["CatBoost"].items()})
    finish_wandb()

    # 4. Random Forest
    print("\n=== Random Forest ===")
    set_seed(seed)
    config = {**vars(args), "model": "random_forest", "n": n, "d": d, "seed": seed}
    init_wandb(
        args.wandb_project, config,
        run_name=f"rf_syn_n{n}_d{d}_s{seed}",
        tags=["synthetic", "random_forest"],
    )
    rf = RandomForestBaseline(task_type=data["task_type"], seed=seed)
    rf.fit(data["X_train"], data["y_train"])
    results["RandomForest"] = evaluate_sklearn_model(
        rf, data["X_test"], data["y_test"], data["task_type"], data.get("y_scaler")
    )
    log_metrics({f"test/{k}": v for k, v in results["RandomForest"].items()})
    finish_wandb()

    # Summary
    print("\n" + "=" * 70)
    print(f"COMPARISON — synthetic n={n}, d={d} (seed={seed})")
    print("=" * 70)
    print(f"{'Model':25s} | {'accuracy':>10s} | {'f1_macro':>10s} | {'auc':>10s}")
    print("-" * 62)
    for name, metrics in results.items():
        print(
            f"{name:25s} | {metrics.get('accuracy', 0):10.4f} "
            f"| {metrics.get('f1_macro', 0):10.4f} | {metrics.get('auc', 0):10.4f}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
