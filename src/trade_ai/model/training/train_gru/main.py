import argparse
import os
from typing import cast

import torch

from trade_ai.config.trading_config import (
    SCHEMA_VERSION,
    Direction,
    model_artifact_paths,
)
from trade_ai.logger import logger

from ...features import FEATURE_SCHEMA_VERSION, GRU_MODEL_INPUT_COLUMNS
from ..labeling import LABEL_SCHEMA_VERSION
from ..rl.oos_data import write_oos_predictions
from .dataBuilder.gru_cache_provider import (
    collect_gru_partitions_from_cache,
    preload_gru_ticker_cache,
)
from .dataBuilder.gru_data_loader import make_gru_DataLoader
from .epoch_utils import fit_gru_fixed_epochs
from .gru_training_config import (
    GRU_DEFAULT_BATCH_SIZE,
    GRU_DEFAULT_LEARNING_RATE,
    GRU_DEFAULT_SEQUENCE_LENGTH,
    GRU_MAX_EPOCHS,
    GRU_MIN_EPOCHS,
)
from .helper import (
    atomic_torch_save,
    predict_gru_partition,
)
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

    model_path, _ = model_artifact_paths(direction, "gru")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    feature_cols = list(GRU_MODEL_INPUT_COLUMNS)

    # DES-3 one-time setup DeviceType and thread limits for training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        # Reserve some CPU capacity for the two data-loader workers.
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    logger.info(
        "Initializing %s GRU training pipeline on device: %s", direction, device
    )

    # Spawned DataLoader workers can import this module to resolve the collate function.
    # Import the plan only when the training process actually starts this pipeline.
    from trade_ai.model.training.trainingDataUtility.walkForwardPlanClass import (
        WalkForwardPlanCache,
    )

    # DES-3 create WalkForwardPlan and ticker cache

    plan = WalkForwardPlanCache.plan
    ticker_cache = preload_gru_ticker_cache(
        direction,
        feature_cols,
        sequence_length,
    )

    # DES-1 Selector and validation stage

    # DES-3 prepare data for selector & validation
    selector_partitions = collect_gru_partitions_from_cache(
        ticker_cache,
        direction,
        sequence_length,
        {
            "fit": (None, plan.validation_start, True, False),
            "validation": (
                plan.validation_start,
                plan.oos_start,
                True,
                False,
            ),
        },
    )
    selector_train_partition = selector_partitions["fit"]
    selector_validation_partition = selector_partitions["validation"]

    # Reuse worker pools across epochs and shuffle fit samples globally by ticker.
    selector_train_data = make_gru_DataLoader(
        selector_train_partition, batch_size, True, device
    )
    selector_validation_data = make_gru_DataLoader(
        selector_validation_partition,
        batch_size,
        False,
        device,
    )

    # DES-3 Run Selector & validation stage
    selection = select_n_validate(
        len(feature_cols),
        learning_rate,
        selector_train_partition,
        selector_validation_partition,
        selector_train_data,
        selector_validation_data,
        epochs,
        device,
    )
    best_epoch = selection.best_epoch
    best_validation_loss = selection.validation_multi_logloss

    # Selector loaders and partitions are no longer needed after best_epoch is chosen.
    del (
        selector_train_data,
        selector_validation_data,
        selector_train_partition,
        selector_validation_partition,
        selector_partitions,
    )

    # DES-1 walk-forward OOS folds stage

    # Generate frozen, expanding-fold predictions for downstream PPO training.
    oos_predictions = run_walk_forward_folds(
        ticker_cache,
        direction,
        plan,
        len(feature_cols),
        best_epoch,
        batch_size,
        learning_rate,
        device,
        sequence_length,
    )

    # DES-1 Final Fit stage

    # DES-3 prepare data for Final Fit
    final_partitions = collect_gru_partitions_from_cache(
        ticker_cache,
        direction,
        sequence_length,
        {
            "fit": (None, plan.final_holdout_start, True, False),
            "final": (plan.final_holdout_start, None, False, True),
        },
    )

    final_fit_train_partition = final_partitions["fit"]

    final_fit_train_data = make_gru_DataLoader(
        final_fit_train_partition, batch_size, True, device
    )

    # Refit with the selected iteration count, leaving the newest dates untouched.
    final_model = fit_gru_fixed_epochs(
        final_fit_train_data,
        len(feature_cols),
        best_epoch,
        learning_rate,
        device,
        seed=42 + len(plan.oos_folds) + 1,
        stage="final-fit",
    )

    del (final_fit_train_partition, final_fit_train_data)
    # Write through the shared artifact contract so inference loads this trainer's checkpoint.

    atomic_torch_save(
        {
            "trading_schema_version": SCHEMA_VERSION,
            "direction": direction,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "label_schema_version": LABEL_SCHEMA_VERSION,
            "feature_columns": feature_cols,
            "selection_best_epoch": best_epoch,
            "selection_validation_loss": best_validation_loss,
            "final_fit_sequences": int(
                sum(len(dataset) for dataset, _ in final_partitions["fit"].values())
            ),
            "final_fit_cutoff": plan.final_holdout_start.date().isoformat(),
            "walk_forward_folds": len(plan.oos_folds),
            "state_dict": final_model.state_dict(),
        },
        model_path,
    )
    final_metadata, final_probabilities = predict_gru_partition(
        final_model,
        final_partitions["final"],
        batch_size,
        device,
    )
    final_metadata["fold_id"] = "final_holdout"
    final_metadata["model_training_cutoff"] = (
        plan.final_holdout_start.date().isoformat()
    )

    oos_path = write_oos_predictions(
        direction,
        "gru",
        oos_predictions.metadata,
        oos_predictions.probabilities,
        partition="oos",
    )
    final_path = write_oos_predictions(
        direction,
        "gru",
        final_metadata,
        final_probabilities,
        partition="final",
    )
    logger.info(
        "Saved refit %s GRU checkpoint through %s after selecting %d epochs: %s",
        direction,
        plan.final_holdout_start.date(),
        best_epoch,
        model_path,
    )
    logger.info(
        "Saved %s GRU prediction streams: oos=%s final=%s",
        direction,
        oos_path,
        final_path,
    )
    # Release the run-level feature cache after all prediction streams are persisted.
    del final_partitions, final_model, ticker_cache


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
