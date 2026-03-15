from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> dict:
    """Compute classification metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }

    if y_proba is not None:
        n_classes = y_proba.shape[1] if y_proba.ndim > 1 else 2
        try:
            if n_classes == 2:
                metrics["auc"] = roc_auc_score(y_true, y_proba[:, 1])
            else:
                metrics["auc"] = roc_auc_score(
                    y_true, y_proba, multi_class="ovr", average="macro",
                )
        except ValueError:
            metrics["auc"] = 0.0
        if np.isfinite(y_proba).all():
            metrics["log_loss"] = log_loss(y_true, y_proba)
        else:
            metrics["log_loss"] = float("nan")

    return metrics


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scaler=None,
) -> dict:
    """Compute regression metrics. If y_scaler provided, also report original-scale RMSE."""
    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }
    if y_scaler is not None:
        y_true_orig = y_scaler.inverse_transform(y_true.reshape(-1, 1)).flatten()
        y_pred_orig = y_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
        metrics["rmse_original"] = float(np.sqrt(mean_squared_error(y_true_orig, y_pred_orig)))
    return metrics


@torch.no_grad()
def evaluate_pytorch_model(
    model: nn.Module,
    data_loader: DataLoader,
    task_type: str,
    device: str = "cuda",
    y_scaler=None,
) -> dict:
    """Evaluate a PyTorch model on a DataLoader."""
    model.eval()
    all_preds = []
    all_proba = []
    all_targets = []

    for X_batch, y_batch in data_loader:
        X_batch = X_batch.to(device)
        logits = model(X_batch)

        if task_type == "classification":
            all_preds.append(logits.argmax(dim=-1).cpu())
            all_proba.append(torch.softmax(logits, dim=-1).cpu())
        else:
            all_preds.append(logits.squeeze(-1).cpu())
        all_targets.append(y_batch)

    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()

    if task_type == "classification":
        all_proba = torch.cat(all_proba).numpy()
        return compute_classification_metrics(all_targets, all_preds, all_proba)
    else:
        return compute_regression_metrics(all_targets, all_preds, y_scaler)


def evaluate_sklearn_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    task_type: str,
    y_scaler=None,
) -> dict:
    """Evaluate a sklearn-style model (CatBoost, RandomForest)."""
    y_pred = model.predict(X).flatten()

    if task_type == "classification":
        y_pred_int = y_pred.astype(int)
        y_proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None
        return compute_classification_metrics(y, y_pred_int, y_proba)
    else:
        return compute_regression_metrics(y, y_pred, y_scaler)
