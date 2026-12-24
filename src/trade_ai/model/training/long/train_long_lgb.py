"""Entry point for training the long LightGBM specialist."""

from typing import Any

from trade_ai.model.training.train_lgb.main import LGB_TrainingClass


def train_long_lgb(**kwargs: Any) -> bool:
    """Train the long-side LightGBM checkpoint."""
    # Keep the direction bound to this trainer instance for the full lifecycle.
    return LGB_TrainingClass(direction="long").train(**kwargs)


__all__ = ["train_long_lgb"]
