# src/utils/

Shared utilities: logging, reproducibility helpers, and common functions.

Key responsibilities:
- Global seed setting (torch, numpy, random)
- wandb initialization and config logging
- Any shared helper functions used across subpackages

## Files

| File          | Purpose              |
|---------------|----------------------|
| `__init__.py` | Re-exports: set_seed, init_wandb, log_metrics, finish_wandb |
| `seed.py`     | Global seed setting (random, numpy, torch, cuda, cudnn) |
| `logging.py`  | wandb initialization, metric logging, and run cleanup |
