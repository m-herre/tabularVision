"""ViT size sweep for InteractionMapViT.

Tests smaller ViT configurations to reduce overfitting.
Only runs InteractionMapViT (baselines already established).

Supports SLURM array jobs via --task_id to iterate over configs.

Usage:
    SCRIPT=experiments/vit_size_sweep.py \
    ARGS="--seed 42" \
    sbatch --array=0-9%4 experiments/submit_parallel.sh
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

# Sweep grid: (dataset, vit_depth, vit_embed_dim, vit_num_heads)
# Current baseline: depth=6, embed_dim=192, heads=3
SWEEP_CONFIGS = [
    # Tiny ViT (depth=2, embed_dim=64, heads=2)
    ("credit-g", 2, 64, 2),
    ("diabetes", 2, 64, 2),
    ("vehicle", 2, 64, 2),
    ("higgs", 2, 64, 2),
    ("california", 2, 64, 2),
    # Small ViT (depth=3, embed_dim=96, heads=3)
    ("credit-g", 3, 96, 3),
    ("diabetes", 3, 96, 3),
    ("vehicle", 3, 96, 3),
    ("higgs", 3, 96, 3),
    ("california", 3, 96, 3),
]


def parse_args():
    parser = argparse.ArgumentParser(description="ViT size sweep")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--task_id", type=int, default=-1,
        help="SLURM array task ID. Selects config from SWEEP_CONFIGS.",
    )

    # InteractionMap encoder (fixed across sweep)
    parser.add_argument("--phi", type=str, default="bilinear")
    parser.add_argument("--grid_size", type=int, default=32)
    parser.add_argument("--patch_size", type=int, default=4)
    parser.add_argument("--num_channels", type=int, default=4)
    parser.add_argument("--embed_dim", type=int, default=16)

    # Training
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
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

    dataset_name, vit_depth, vit_embed_dim, vit_num_heads = SWEEP_CONFIGS[args.task_id]

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Dataset: {dataset_name} | seed: {args.seed}")
    print(f"ViT config: depth={vit_depth}, embed_dim={vit_embed_dim}, heads={vit_num_heads}")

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
        vit_embed_dim=vit_embed_dim,
        vit_depth=vit_depth,
        vit_num_heads=vit_num_heads,
        dropout=args.dropout,
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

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

    run_name = f"vit_d{vit_depth}_e{vit_embed_dim}_{dataset_name}_s{args.seed}"
    init_wandb(
        args.wandb_project,
        {**vars(args), "model": "interaction_map_vit",
         "vit_depth": vit_depth, "vit_embed_dim": vit_embed_dim,
         "vit_num_heads": vit_num_heads, "dataset": dataset_name},
        run_name=run_name,
        tags=["vit_size_sweep", dataset_name],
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

    print(f"\n{'='*70}")
    print(f"RESULT — {dataset_name} | depth={vit_depth} embed={vit_embed_dim} heads={vit_num_heads} | params={n_params:,}")
    print(f"{'='*70}")
    for k, v in sorted(metrics.items()):
        print(f"  {k:15s} = {v:.4f}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
