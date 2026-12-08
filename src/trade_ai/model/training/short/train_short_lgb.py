"""Entry point for training the short LightGBM specialist."""

from trade_ai.model.training.train_lgb.index import LGB_TrainingClass


def train_short_lgb() -> bool:
    """Train the short-side LightGBM checkpoint."""
    # Reuse the shared trainer while keeping short-side artifacts and labels isolated.
    return LGB_TrainingClass(direction="short").train()


__all__ = ["train_short_lgb"]
