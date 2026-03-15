# src/training/

Training loop, evaluation, and metrics.

Handles the train/eval cycle, loss computation, metric logging to wandb,
and checkpoint management. All hyperparameters come from config or
function arguments — no hardcoded values.

## Files

| File           | Purpose              |
|----------------|----------------------|
| `__init__.py`  | Re-exports: Trainer, evaluate_pytorch_model, evaluate_sklearn_model, metric helpers |
| `trainer.py`   | Training loop with early stopping, epoch logging, and best-model restoration |
| `evaluate.py`  | Evaluation functions for PyTorch and sklearn models, metric computation |
