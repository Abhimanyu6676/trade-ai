"""Entry point for training the short LightGBM specialist."""

from typing import Any

from trade_ai.model.training.train_lgb.main import LGB_TrainingClass


def train_short_lgb(**kwargs: Any) -> bool:
    """Train the short-side LightGBM checkpoint."""
    # Reuse the shared trainer while keeping short-side artifacts and labels isolated.
    return LGB_TrainingClass(direction="short").train(**kwargs)


__all__ = ["train_short_lgb"]
