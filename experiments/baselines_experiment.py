"""Baseline experiments: CatBoost, Random Forest, FT-Transformer.

Runs all three baselines on a given dataset for comparison with InteractionMapViT.

Usage:
    SCRIPT=experiments/baselines_experiment.py \
    ARGS="--dataset credit-g --seed 42" \
    sbatch experiments/submit.sh
"""

import argparse

import torch

from src.data.datasets import load_dataset
from src.data.torch_datasets import get_dataloaders
from src.models.baselines import CatBoostBaseline, FTTransformerBaseline, RandomForestBaseline
from src.training.evaluate import evaluate_pytorch_model, evaluate_sklearn_model
from src.training.trainer import Trainer
from src.utils.logging import finish_wandb, init_wandb, log_metrics
from src.utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Baseline experiments")

    # Data
    parser.add_argument("--dataset", type=str, default="credit-g")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--test_size", type=float, default=0.2)

    # FT-Transformer
    parser.add_argument("--ft_n_blocks", type=int, default=3)
    parser.add_argument("--ft_d_block", type=int, default=192)
    parser.add_argument("--ft_lr", type=float, default=1e-4)
    parser.add_argument("--ft_weight_decay", type=float, default=1e-5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--n_epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=4)

    # Logging
    parser.add_argument("--wandb_project", type=str, default="tabular-vit")

    return parser.parse_args()


def run_catboost(data, args):
    """Train and evaluate CatBoost."""
    print("\n--- CatBoost ---")
    model = CatBoostBaseline(task_type=data["task_type"], seed=args.seed)
    model.fit(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
    test_metrics = evaluate_sklearn_model(model, data["X_test"], data["y_test"], data["task_type"], data.get("y_scaler"))
    print(f"Test: {test_metrics}")
    return test_metrics


def run_random_forest(data, args):
    """Train and evaluate Random Forest."""
    print("\n--- Random Forest ---")
    model = RandomForestBaseline(task_type=data["task_type"], seed=args.seed)
    model.fit(data["X_train"], data["y_train"])
    test_metrics = evaluate_sklearn_model(model, data["X_test"], data["y_test"], data["task_type"], data.get("y_scaler"))
    print(f"Test: {test_metrics}")
    return test_metrics


def run_ft_transformer(data, args, device):
    """Train and evaluate FT-Transformer."""
    print("\n--- FT-Transformer ---")
    n_features = data["X_train"].shape[1]
    n_classes = data["n_classes"] if data["task_type"] == "classification" else 1

    model = FTTransformerBaseline(
        n_features=n_features,
        n_classes=n_classes,
        task_type=data["task_type"],
        n_blocks=args.ft_n_blocks,
        d_block=args.ft_d_block,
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
        model.parameters(), lr=args.ft_lr, weight_decay=args.ft_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.n_epochs,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        task_type=data["task_type"],
        device=device,
        n_classes=data["n_classes"],
        scheduler=scheduler,
    )

    trainer.fit(train_loader, val_loader, n_epochs=args.n_epochs, patience=args.patience)
    test_metrics = evaluate_pytorch_model(model, test_loader, data["task_type"], device, data.get("y_scaler"))
    print(f"Test: {test_metrics}")
    return test_metrics


def main():
    args = parse_args()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Config: {vars(args)}")

    data = load_dataset(
        args.dataset, seed=args.seed,
        test_size=args.test_size, val_size=args.val_size,
    )
    print(f"Dataset: {args.dataset} | n_features={data['X_train'].shape[1]} | "
          f"train={data['X_train'].shape[0]} val={data['X_val'].shape[0]} test={data['X_test'].shape[0]}")

    # Wandb (one run per baseline)
    all_results = {}

    # CatBoost
    init_wandb(args.wandb_project, {**vars(args), "model": "catboost"},
               run_name=f"catboost_{args.dataset}_s{args.seed}",
               tags=["baseline", "catboost", args.dataset])
    all_results["catboost"] = run_catboost(data, args)
    log_metrics({f"test/{k}": v for k, v in all_results["catboost"].items()})
    finish_wandb()

    # Random Forest
    set_seed(args.seed)
    init_wandb(args.wandb_project, {**vars(args), "model": "random_forest"},
               run_name=f"rf_{args.dataset}_s{args.seed}",
               tags=["baseline", "random_forest", args.dataset])
    all_results["random_forest"] = run_random_forest(data, args)
    log_metrics({f"test/{k}": v for k, v in all_results["random_forest"].items()})
    finish_wandb()

    # FT-Transformer
    set_seed(args.seed)
    init_wandb(args.wandb_project, {**vars(args), "model": "ft_transformer"},
               run_name=f"ftt_{args.dataset}_s{args.seed}",
               tags=["baseline", "ft_transformer", args.dataset])
    all_results["ft_transformer"] = run_ft_transformer(data, args, device)
    log_metrics({f"test/{k}": v for k, v in all_results["ft_transformer"].items()})
    finish_wandb()

    # Summary
    print("\n" + "=" * 60)
    print(f"BASELINE RESULTS — {args.dataset} (seed={args.seed})")
    print("=" * 60)
    for name, metrics in all_results.items():
        print(f"  {name:20s}: {metrics}")
    print("=" * 60)


if __name__ == "__main__":
    main()
