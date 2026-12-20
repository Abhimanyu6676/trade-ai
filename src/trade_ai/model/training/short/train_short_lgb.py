"""Entry point for training the short LightGBM specialist."""

from trade_ai.db.schema import ModelTrainingDataSchema
from trade_ai.model.training.train_lgb.main import LGB_TrainingClass


def train_short_lgb(*, model_data: ModelTrainingDataSchema | None = None) -> bool:
    """Train the short-side LightGBM checkpoint."""
    # Reuse the shared trainer while keeping short-side artifacts and labels isolated.
    return LGB_TrainingClass(direction="short").train(model_data=model_data)


__all__ = ["train_short_lgb"]
