import argparse
import os
from typing import cast

import torch

from trade_ai.config.trading_config import (
    Direction,
)
from trade_ai.logger import logger

from ...features import GRU_MODEL_INPUT_COLUMNS
from ..rl.oos_data import merge_oos_predictions, write_oos_predictions
from ..trainingDataUtility.walkForwardPlanClass import (
    WalkForwardPlanCache,
)
from .dataBuilder.gru_cache_provider import (
    preload_gru_ticker_cache,
)
from .gru_training_config import (
    GRU_DEFAULT_BATCH_SIZE,
    GRU_DEFAULT_LEARNING_RATE,
    GRU_DEFAULT_SEQUENCE_LENGTH,
    GRU_MAX_EPOCHS,
    GRU_MIN_EPOCHS,
)
from .trainingStages.final_fit import run_final_fit
from .trainingStages.selection import select_n_validate
from .trainingStages.walk_forward_folds import run_walk_forward_folds


def train_gru_model(
    direction: Direction = "long",
    epochs: int = GRU_MAX_EPOCHS,
    sequence_length: int = GRU_DEFAULT_SEQUENCE_LENGTH,
    batch_size: int = GRU_DEFAULT_BATCH_SIZE,
    learning_rate: float = GRU_DEFAULT_LEARNING_RATE,
):
    """Select GRU epochs, create expanding OOS forecasts, then refit for inference."""
    if not GRU_MIN_EPOCHS <= epochs <= GRU_MAX_EPOCHS:
        raise ValueError(
            f"epochs must be between {GRU_MIN_EPOCHS} and {GRU_MAX_EPOCHS}"
        )
    if sequence_length < 1 or batch_size < 1:
        raise ValueError("sequence_length and batch_size must be at least 1")

    # DES: one-time setup DeviceType and thread limits for training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        # Reserve some CPU capacity for the two data-loader workers.
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    logger.info(
        "Initializing %s GRU training pipeline on device: %s", direction, device
    )

    # DES: create WalkForwardPlan and ticker cache

    feature_cols = list(GRU_MODEL_INPUT_COLUMNS)

    plan = WalkForwardPlanCache.plan
    ticker_cache = preload_gru_ticker_cache(
        direction,
        feature_cols,
        sequence_length,
    )

    # DES-1 Selector and validation stage

    selection = select_n_validate(
        feature_count=len(feature_cols),
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=batch_size,
        sequence_length=sequence_length,
        device=device,
        ticker_cache=ticker_cache,
        direction=direction,
        WalkForwardPlan=plan,
    )
    best_epoch = selection.best_epoch
    best_validation_loss = selection.validation_multi_logloss

    # DES-1 walk-forward OOS folds stage

    # Generate frozen, expanding-fold predictions for downstream PPO training.
    oosProbabilities = run_walk_forward_folds(
        ticker_cache=ticker_cache,
        direction=direction,
        WalkForwardPlan=plan,
        feature_count=len(feature_cols),
        best_epoch=best_epoch,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
        sequence_length=sequence_length,
        save_predictions=False,
    )

    # DES-1 Run Final Fit stage

    finalFitReturn = run_final_fit(
        ticker_cache=ticker_cache,
        WalkForwardPlan=plan,
        torchDeviceType=device,
        direction=direction,
        sequence_length=sequence_length,
        batch_size=batch_size,
        feature_cols=feature_cols,
        best_epoch=best_epoch,
        learning_rate=learning_rate,
        best_validation_loss=best_validation_loss,
        save_predictions=False,
    )

    # DES-1 Save OOS & Final Predictions

    oos_prediction_path = write_oos_predictions(
        direction=direction,
        family="gru",
        partition="oos",
        mergedFrame=merge_oos_predictions(
            oosProbabilities.metadata, oosProbabilities.probabilities
        ),
    )
    logger.info(
        "Saved %s GRU oos prediction streams at path: %s",
        direction,
        oos_prediction_path,
    )

    final_prediction_path = write_oos_predictions(
        direction=direction,
        family="gru",
        partition="final",
        mergedFrame=merge_oos_predictions(
            finalFitReturn.predictionsData.metadata,
            finalFitReturn.predictionsData.probabilities,
        ),
    )
    logger.info(
        "Saved %s GRU final-fit prediction streams at path: %s",
        direction,
        final_prediction_path,
    )


def main() -> None:
    """Run one directional GRU training pipeline from the command line."""
    # Require an explicit direction so each run writes only one side's artifacts.
    parser = argparse.ArgumentParser(description="Train the shared GRU specialist.")
    parser.add_argument("--direction", choices=("long", "short"), required=True)
    parser.add_argument("--epochs", type=int, default=GRU_MAX_EPOCHS)
    parser.add_argument(
        "--sequence-length", type=int, default=GRU_DEFAULT_SEQUENCE_LENGTH
    )
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    arguments = parser.parse_args()
    direction = cast(Direction, arguments.direction)
    train_gru_model(
        direction=direction,
        epochs=arguments.epochs,
        sequence_length=arguments.sequence_length,
        batch_size=arguments.batch_size,
        learning_rate=arguments.learning_rate,
    )


if __name__ == "__main__":
    main()
