"""Entry point for training the long LightGBM specialist."""

from trade_ai.db.schema import ModelTrainingDataSchema
from trade_ai.model.training.train_lgb.main import LGB_TrainingClass


def train_long_lgb(*, model_data: ModelTrainingDataSchema | None = None) -> bool:
    """Train the long-side LightGBM checkpoint."""
    # Keep the direction bound to this trainer instance for the full lifecycle.
    return LGB_TrainingClass(direction="long").train(model_data=model_data)


__all__ = ["train_long_lgb"]
