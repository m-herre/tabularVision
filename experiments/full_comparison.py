"""Full comparison: InteractionMapViT vs all baselines on a dataset.

Runs InteractionMapViT (elementwise product) + CatBoost + Random Forest +
FT-Transformer and prints a comparison table.

Supports SLURM array jobs via --task_id to iterate over datasets.

Usage:
    # Single dataset
    SCRIPT=experiments/full_comparison.py \
    ARGS="--dataset credit-g --seed 42" \
    sbatch experiments/submit.sh

    # Sweep across datasets (edit --array=0-3%2 in submit_parallel.sh)
    SCRIPT=experiments/full_comparison.py \
    ARGS="--seed 42" \
    sbatch experiments/submit_parallel.sh
"""

import argparse

import torch

from src.data.datasets import DATASET_REGISTRY, load_dataset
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

DATASETS_ORDERED = ["credit-g", "diabetes", "vehicle", "california", "higgs"]


def parse_args():
    parser = argparse.ArgumentParser(description="Full comparison experiment")

    # Data
    parser.add_argument("--dataset", type=str, default="credit-g")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--task_id",
        type=int,
        default=-1,
        help="SLURM array task ID. If >= 0, selects dataset from DATASETS_ORDERED.",
    )

    # InteractionMap ViT
    parser.add_argument("--phi", type=str, default="bilinear",
                        choices=["elementwise_product", "cosine_similarity", "bilinear", "mlp"])
    parser.add_argument("--grid_size", type=int, default=32)
    parser.add_argument("--patch_size", type=int, default=4)
    parser.add_argument("--num_channels", type=int, default=4)
    parser.add_argument("--embed_dim", type=int, default=16)
    parser.add_argument("--vit_embed_dim", type=int, default=96)
    parser.add_argument("--vit_depth", type=int, default=3)
    parser.add_argument("--vit_num_heads", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--shuffle_map", action="store_true", default=False)

    # Training (shared)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--n_epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=4)

    # Logging
    parser.add_argument("--wandb_project", type=str, default="tabular-vit")

    return parser.parse_args()


def train_interaction_map_vit(data, args, device):
    """Train InteractionMapViT and return test metrics."""
    n_features = data["X_train"].shape[1]
    n_classes = data["n_classes"] if data["task_type"] == "classification" else 1

    model = InteractionMapViT(
        n_features=n_features,
        n_classes=n_classes,
        task_type=data["task_type"],
        grid_size=args.grid_size,
        patch_size=args.patch_size,
        phi=args.phi,
        num_channels=args.num_channels,
        embed_dim=args.embed_dim,
        shuffle_map=args.shuffle_map,
        vit_embed_dim=args.vit_embed_dim,
        vit_depth=args.vit_depth,
        vit_num_heads=args.vit_num_heads,
        dropout=args.dropout,
    )

    train_loader, val_loader, test_loader = get_dataloaders(
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        data["X_test"],
        data["y_test"],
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

    return evaluate_pytorch_model(model, test_loader, data["task_type"], device, data.get("y_scaler"))


def train_ft_transformer(data, args, device):
    """Train FT-Transformer and return test metrics."""
    n_features = data["X_train"].shape[1]
    n_classes = data["n_classes"] if data["task_type"] == "classification" else 1

    model = FTTransformerBaseline(
        n_features=n_features,
        n_classes=n_classes,
        task_type=data["task_type"],
    )

    train_loader, val_loader, test_loader = get_dataloaders(
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        data["X_test"],
        data["y_test"],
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

    return evaluate_pytorch_model(model, test_loader, data["task_type"], device, data.get("y_scaler"))


def main():
    args = parse_args()

    # Select dataset from array if task_id provided
    if args.task_id >= 0:
        args.dataset = DATASETS_ORDERED[args.task_id]

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Dataset: {args.dataset} | seed: {args.seed}")

    data = load_dataset(args.dataset, seed=args.seed)
    results = {}

    # 1. InteractionMapViT
    print("\n=== InteractionMapViT ===")
    set_seed(args.seed)
    init_wandb(
        args.wandb_project,
        {**vars(args), "model": "interaction_map_vit"},
        run_name=f"imap_{args.dataset}_s{args.seed}",
        tags=["interaction_map", args.dataset],
    )
    results["InteractionMapViT"] = train_interaction_map_vit(data, args, device)
    log_metrics({f"test/{k}": v for k, v in results["InteractionMapViT"].items()})
    finish_wandb()

    # 2. FT-Transformer
    print("\n=== FT-Transformer ===")
    set_seed(args.seed)
    init_wandb(
        args.wandb_project,
        {**vars(args), "model": "ft_transformer"},
        run_name=f"ftt_{args.dataset}_s{args.seed}",
        tags=["baseline", "ft_transformer", args.dataset],
    )
    results["FT-Transformer"] = train_ft_transformer(data, args, device)
    log_metrics({f"test/{k}": v for k, v in results["FT-Transformer"].items()})
    finish_wandb()

    # 3. CatBoost
    print("\n=== CatBoost ===")
    set_seed(args.seed)
    init_wandb(
        args.wandb_project,
        {**vars(args), "model": "catboost"},
        run_name=f"catboost_{args.dataset}_s{args.seed}",
        tags=["baseline", "catboost", args.dataset],
    )
    cb = CatBoostBaseline(task_type=data["task_type"], seed=args.seed)
    cb.fit(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
    results["CatBoost"] = evaluate_sklearn_model(
        cb, data["X_test"], data["y_test"], data["task_type"], data.get("y_scaler")
    )
    log_metrics({f"test/{k}": v for k, v in results["CatBoost"].items()})
    finish_wandb()

    # 4. Random Forest
    print("\n=== Random Forest ===")
    set_seed(args.seed)
    init_wandb(
        args.wandb_project,
        {**vars(args), "model": "random_forest"},
        run_name=f"rf_{args.dataset}_s{args.seed}",
        tags=["baseline", "random_forest", args.dataset],
    )
    rf = RandomForestBaseline(task_type=data["task_type"], seed=args.seed)
    rf.fit(data["X_train"], data["y_train"])
    results["RandomForest"] = evaluate_sklearn_model(
        rf, data["X_test"], data["y_test"], data["task_type"], data.get("y_scaler")
    )
    log_metrics({f"test/{k}": v for k, v in results["RandomForest"].items()})
    finish_wandb()

    # Summary
    primary = "accuracy" if data["task_type"] == "classification" else "r2"
    print("\n" + "=" * 70)
    print(f"COMPARISON — {args.dataset} (seed={args.seed})")
    print("=" * 70)
    if data["task_type"] == "classification":
        print(f"{'Model':25s} | {'accuracy':>10s} | {'f1_macro':>10s} | {'auc':>10s}")
        print("-" * 62)
        for name, metrics in results.items():
            print(f"{name:25s} | {metrics.get('accuracy', 0):10.4f} | {metrics.get('f1_macro', 0):10.4f} | {metrics.get('auc', 0):10.4f}")
    else:
        print(f"{'Model':25s} | {'r2':>10s} | {'rmse':>10s} | {'rmse_orig':>12s}")
        print("-" * 65)
        for name, metrics in results.items():
            rmse_orig = metrics.get("rmse_original", 0)
            print(f"{name:25s} | {metrics.get('r2', 0):10.4f} | {metrics.get('rmse', 0):10.4f} | {rmse_orig:12.1f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
