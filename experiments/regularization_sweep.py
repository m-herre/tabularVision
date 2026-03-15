"""Regularization sweep for InteractionMapViT.

Tests dropout and weight_decay combinations on selected datasets.
Only runs InteractionMapViT (baselines already established).

Supports SLURM array jobs via --task_id to iterate over configs.

Usage:
    SCRIPT=experiments/regularization_sweep.py \
    ARGS="--seed 42 --phi bilinear --embed_dim 16 --num_channels 4" \
    sbatch experiments/submit_parallel.sh
"""

import argparse

import torch

from src.data.datasets import load_dataset
from src.data.torch_datasets import get_dataloaders
from src.models.interaction_map_vit import InteractionMapViT
from src.training.evaluate import evaluate_pytorch_model
from src.training.trainer import Trainer
from src.utils.logging import finish_wandb, init_wandb, log_metrics
from src.utils.seed import set_seed

# Sweep grid: (dataset, dropout, weight_decay)
SWEEP_CONFIGS = [
    ("credit-g", 0.2, 1e-3),
    ("credit-g", 0.2, 1e-2),
    ("credit-g", 0.3, 1e-3),
    ("credit-g", 0.3, 1e-2),
    ("higgs", 0.2, 1e-3),
    ("higgs", 0.2, 1e-2),
    ("higgs", 0.3, 1e-3),
    ("higgs", 0.3, 1e-2),
]


def parse_args():
    parser = argparse.ArgumentParser(description="Regularization sweep")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--task_id", type=int, default=-1,
        help="SLURM array task ID. Selects config from SWEEP_CONFIGS.",
    )

    # InteractionMap ViT
    parser.add_argument("--phi", type=str, default="bilinear")
    parser.add_argument("--grid_size", type=int, default=32)
    parser.add_argument("--patch_size", type=int, default=4)
    parser.add_argument("--num_channels", type=int, default=4)
    parser.add_argument("--embed_dim", type=int, default=16)
    parser.add_argument("--vit_embed_dim", type=int, default=192)
    parser.add_argument("--vit_depth", type=int, default=6)
    parser.add_argument("--vit_num_heads", type=int, default=3)

    # Training
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--n_epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=4)

    # Logging
    parser.add_argument("--wandb_project", type=str, default="tabular-vit")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.task_id < 0 or args.task_id >= len(SWEEP_CONFIGS):
        raise ValueError(f"task_id must be 0-{len(SWEEP_CONFIGS)-1}, got {args.task_id}")

    dataset_name, dropout, weight_decay = SWEEP_CONFIGS[args.task_id]

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Dataset: {dataset_name} | seed: {args.seed}")
    print(f"Regularization: dropout={dropout}, weight_decay={weight_decay}")

    data = load_dataset(dataset_name, seed=args.seed)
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
        vit_embed_dim=args.vit_embed_dim,
        vit_depth=args.vit_depth,
        vit_num_heads=args.vit_num_heads,
        dropout=dropout,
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
        model.parameters(), lr=args.lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.n_epochs
    )

    run_name = f"reg_{dataset_name}_do{dropout}_wd{weight_decay:.0e}_s{args.seed}"
    init_wandb(
        args.wandb_project,
        {**vars(args), "model": "interaction_map_vit",
         "dropout": dropout, "weight_decay": weight_decay, "dataset": dataset_name},
        run_name=run_name,
        tags=["reg_sweep", dataset_name],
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

    metrics = evaluate_pytorch_model(
        model, test_loader, data["task_type"], device, data.get("y_scaler")
    )
    log_metrics({f"test/{k}": v for k, v in metrics.items()})
    finish_wandb()

    print(f"\n{'='*60}")
    print(f"RESULT — {dataset_name} | dropout={dropout} | wd={weight_decay:.0e}")
    print(f"{'='*60}")
    for k, v in sorted(metrics.items()):
        print(f"  {k:15s} = {v:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
