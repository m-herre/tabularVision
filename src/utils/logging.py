from typing import Optional

import wandb


def init_wandb(
    project: str,
    config: dict,
    run_name: Optional[str] = None,
    tags: Optional[list[str]] = None,
) -> wandb.sdk.wandb_run.Run:
    """Initialize a wandb run with the full experiment config attached."""
    run = wandb.init(
        project=project,
        name=run_name,
        config=config,
        tags=tags,
        reinit=True,
    )
    return run


def log_metrics(metrics: dict, step: Optional[int] = None) -> None:
    """Log metrics to the active wandb run."""
    wandb.log(metrics, step=step)


def finish_wandb() -> None:
    """Finish the active wandb run."""
    wandb.finish()
