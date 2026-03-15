import copy
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.evaluate import compute_classification_metrics, compute_regression_metrics
from src.utils.logging import log_metrics


class Trainer:
    """Generic training loop for PyTorch models with early stopping."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        task_type: str,
        device: str = "cuda",
        n_classes: int = 2,
        scheduler=None,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.task_type = task_type
        self.device = device
        self.n_classes = n_classes
        self.scheduler = scheduler

        if task_type == "classification":
            self.criterion = nn.CrossEntropyLoss()
        else:
            self.criterion = nn.MSELoss()

    def train_epoch(self, train_loader: DataLoader) -> dict:
        """Run one training epoch. Returns metrics dict."""
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        n_batches = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(X_batch)

            if self.task_type == "regression":
                loss = self.criterion(logits.squeeze(-1), y_batch)
            else:
                loss = self.criterion(logits, y_batch)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

            with torch.no_grad():
                if self.task_type == "classification":
                    preds = logits.argmax(dim=-1).cpu()
                else:
                    preds = logits.squeeze(-1).cpu()
                all_preds.append(preds)
                all_targets.append(y_batch.cpu())

        all_preds = torch.cat(all_preds).numpy()
        all_targets = torch.cat(all_targets).numpy()
        avg_loss = total_loss / n_batches

        if self.task_type == "classification":
            metrics = compute_classification_metrics(all_targets, all_preds)
        else:
            metrics = compute_regression_metrics(all_targets, all_preds)

        metrics["loss"] = avg_loss
        return metrics

    @torch.no_grad()
    def evaluate(self, data_loader: DataLoader) -> dict:
        """Evaluate model on a dataset. Returns metrics dict."""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_proba = []
        all_targets = []
        n_batches = 0

        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            logits = self.model(X_batch)

            if self.task_type == "regression":
                loss = self.criterion(logits.squeeze(-1), y_batch)
                preds = logits.squeeze(-1).cpu()
            else:
                loss = self.criterion(logits, y_batch)
                preds = logits.argmax(dim=-1).cpu()
                proba = torch.softmax(logits, dim=-1).cpu()
                all_proba.append(proba)

            total_loss += loss.item()
            n_batches += 1
            all_preds.append(preds)
            all_targets.append(y_batch.cpu())

        all_preds = torch.cat(all_preds).numpy()
        all_targets = torch.cat(all_targets).numpy()
        avg_loss = total_loss / n_batches

        if self.task_type == "classification":
            all_proba = torch.cat(all_proba).numpy() if all_proba else None
            metrics = compute_classification_metrics(all_targets, all_preds, all_proba)
        else:
            metrics = compute_regression_metrics(all_targets, all_preds)

        metrics["loss"] = avg_loss
        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        n_epochs: int,
        patience: int = 20,
    ) -> dict:
        """Full training with early stopping. Returns best val metrics."""
        best_val_loss = float("inf")
        best_val_metrics = {}
        best_state = None
        epochs_without_improvement = 0

        for epoch in range(1, n_epochs + 1):
            epoch_start = time.time()
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            epoch_time = time.time() - epoch_start

            if self.scheduler is not None:
                self.scheduler.step()

            # Log to wandb
            log_dict = {
                "epoch": epoch,
                "epoch_time": epoch_time,
            }
            for k, v in train_metrics.items():
                log_dict[f"train/{k}"] = v
            for k, v in val_metrics.items():
                log_dict[f"val/{k}"] = v
            log_metrics(log_dict, step=epoch)

            # Early stopping
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                best_val_metrics = val_metrics.copy()
                best_state = copy.deepcopy(self.model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epoch % 10 == 0 or epoch == 1:
                primary = "accuracy" if self.task_type == "classification" else "rmse"
                print(
                    f"Epoch {epoch:3d} | "
                    f"train_loss={train_metrics['loss']:.4f} | "
                    f"val_loss={val_metrics['loss']:.4f} | "
                    f"val_{primary}={val_metrics.get(primary, 0):.4f} | "
                    f"{epoch_time:.1f}s"
                )

            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch} (patience={patience})")
                break

        # Restore best weights
        if best_state is not None:
            self.model.load_state_dict(best_state)

        return best_val_metrics
