"""Interaction Map ViT experiment.

Self-contained script that trains an InteractionMapViT on a given dataset
and evaluates on the test set.

Usage:
    SCRIPT=experiments/interaction_map_experiment.py \
    ARGS="--dataset credit-g --seed 42 --phi elementwise_product" \
    sbatch experiments/submit.sh
"""

import argparse
import sys

import torch

from src.data.datasets import load_dataset
from src.data.torch_datasets import get_dataloaders
from src.models.interaction_map_vit import InteractionMapViT
from src.training.evaluate import evaluate_pytorch_model
from src.training.trainer import Trainer
from src.utils.logging import finish_wandb, init_wandb, log_metrics
from src.utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Interaction Map ViT experiment")

    # Data
    parser.add_argument("--dataset", type=str, default="credit-g")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--test_size", type=float, default=0.2)

    # Encoder
    parser.add_argument("--phi", type=str, default="elementwise_product",
                        choices=["elementwise_product", "cosine_similarity", "bilinear", "mlp"])
    parser.add_argument("--grid_size", type=int, default=32)
    parser.add_argument("--num_channels", type=int, default=1)
    parser.add_argument("--embed_dim", type=int, default=0)

    # ViT
    parser.add_argument("--patch_size", type=int, default=4)
    parser.add_argument("--vit_embed_dim", type=int, default=192)
    parser.add_argument("--vit_depth", type=int, default=6)
    parser.add_argument("--vit_num_heads", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)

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


def main():
    args = parse_args()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Config: {vars(args)}")

    # Data
    data = load_dataset(
        args.dataset, seed=args.seed,
        test_size=args.test_size, val_size=args.val_size,
    )
    n_features = data["X_train"].shape[1]
    print(f"Dataset: {args.dataset} | n_features={n_features} | "
          f"train={data['X_train'].shape[0]} val={data['X_val'].shape[0]} test={data['X_test'].shape[0]}")

    train_loader, val_loader, test_loader = get_dataloaders(
        data["X_train"], data["y_train"],
        data["X_val"], data["y_val"],
        data["X_test"], data["y_test"],
        batch_size=args.batch_size,
        task_type=data["task_type"],
        num_workers=args.num_workers,
    )

    # Model
    model = InteractionMapViT(
        n_features=n_features,
        n_classes=data["n_classes"] if data["task_type"] == "classification" else 1,
        task_type=data["task_type"],
        grid_size=args.grid_size,
        patch_size=args.patch_size,
        phi=args.phi,
        num_channels=args.num_channels,
        embed_dim=args.embed_dim,
        vit_embed_dim=args.vit_embed_dim,
        vit_depth=args.vit_depth,
        vit_num_heads=args.vit_num_heads,
        dropout=args.dropout,
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    # Wandb
    run_name = f"imap_{args.phi}_{args.dataset}_s{args.seed}"
    init_wandb(
        project=args.wandb_project,
        config={**vars(args), "n_features": n_features, "n_params": n_params},
        run_name=run_name,
        tags=["interaction_map", args.dataset, args.phi],
    )

    # Train
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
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

    best_val = trainer.fit(
        train_loader, val_loader,
        n_epochs=args.n_epochs, patience=args.patience,
    )

    # Test
    test_metrics = evaluate_pytorch_model(model, test_loader, data["task_type"], device, data.get("y_scaler"))
    log_metrics({f"test/{k}": v for k, v in test_metrics.items()})

    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Dataset: {args.dataset} | phi: {args.phi} | seed: {args.seed}")
    print(f"Best val: {best_val}")
    print(f"Test:     {test_metrics}")
    print("=" * 60)

    finish_wandb()


if __name__ == "__main__":
    main()
