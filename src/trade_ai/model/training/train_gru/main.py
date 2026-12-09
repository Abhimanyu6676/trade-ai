import argparse
import os
from typing import cast

import numpy as np
import pandas as pd
import torch

from trade_ai.config.trading_config import (
    SCHEMA_VERSION,
    Direction,
    model_artifact_paths,
)
from trade_ai.logger import logger
from trade_ai.model.training.trainingDataUtility.walkForwardPlanClass import (
    WalkForwardPlanCache,
)

from ...features import FEATURE_SCHEMA_VERSION, GRU_MODEL_INPUT_COLUMNS
from ..labeling import LABEL_SCHEMA_VERSION
from ..rl.oos_data import write_oos_predictions
from .gru_training_config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SEQUENCE_LENGTH,
    MAX_EPOCHS,
    MIN_EPOCHS,
)
from .helper import (
    atomic_torch_save,
    collect_gru_partitions_from_cache,
    fit_gru_fixed_epochs,
    make_gru_loader,
    predict_gru_partition,
    preload_gru_ticker_cache,
)
from .trainingStages.selection import select_n_validate


def train_gru_model(
    direction: Direction = "long",
    epochs: int = MAX_EPOCHS,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
):
    """Select GRU epochs, create expanding OOS forecasts, then refit for inference."""
    if not MIN_EPOCHS <= epochs <= MAX_EPOCHS:
        raise ValueError(f"epochs must be between {MIN_EPOCHS} and {MAX_EPOCHS}")
    if sequence_length < 1 or batch_size < 1:
        raise ValueError("sequence_length and batch_size must be at least 1")

    model_path, _ = model_artifact_paths(direction, "gru")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    feature_cols = list(GRU_MODEL_INPUT_COLUMNS)

    # DES-1 one-time setup DeviceType and thread limits for training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        # Reserve some CPU capacity for the two data-loader workers.
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    logger.info(
        "Initializing %s GRU training pipeline on device: %s", direction, device
    )

    # DES-1 create WalkForwardPlan and prepare Data for selector training and validation stage
    plan = WalkForwardPlanCache.plan
    ticker_cache = preload_gru_ticker_cache(
        direction,
        feature_cols,
        sequence_length,
    )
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
    selector_train_data = make_gru_loader(
        selector_train_partition, batch_size, True, device
    )
    selector_validation_data = make_gru_loader(
        selector_validation_partition,
        batch_size,
        False,
        device,
    )

    # DES-1 Selector & validation stage
    selection = select_n_validate(
        len(feature_cols),
        learning_rate,
        selector_train_data,
        selector_validation_data,
        epochs,
        device,
    )
    best_epoch = selection.best_epoch
    best_validation_loss = selection.best_validation_loss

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
    oos_metadata_parts: list[pd.DataFrame] = []
    oos_probability_parts: list[np.ndarray] = []
    for fold_index, (fold_start, fold_end) in enumerate(plan.oos_folds, start=1):
        fold_partitions = collect_gru_partitions_from_cache(
            ticker_cache,
            direction,
            sequence_length,
            {
                "fit": (None, fold_start, True, False),
                "oos": (fold_start, fold_end, False, True),
            },
        )
        fold_model = fit_gru_fixed_epochs(
            fold_partitions["fit"],
            len(feature_cols),
            best_epoch,
            batch_size,
            learning_rate,
            device,
            seed=42 + fold_index,
        )
        fold_metadata, fold_probabilities = predict_gru_partition(
            fold_model,
            fold_partitions["oos"],
            batch_size,
            device,
        )
        fold_metadata["fold_id"] = f"fold_{fold_index}"
        fold_metadata["model_training_cutoff"] = fold_start.date().isoformat()
        oos_metadata_parts.append(fold_metadata)
        oos_probability_parts.append(fold_probabilities)
        logger.info(
            "%s GRU walk-forward fold %d/%d: fit tickers=%d OOS rows=%d "
            "OOS dates=%s..%s",
            direction,
            fold_index,
            len(plan.oos_folds),
            len(fold_partitions["fit"]),
            len(fold_metadata),
            fold_start.date(),
            (fold_end - pd.Timedelta(days=1)).date(),
        )
        # Fold datasets and their model can be reclaimed before constructing the next fold.
        del fold_partitions, fold_model, fold_metadata, fold_probabilities

    final_partitions = collect_gru_partitions_from_cache(
        ticker_cache,
        direction,
        sequence_length,
        {
            "fit": (None, plan.final_holdout_start, True, False),
            "final": (plan.final_holdout_start, None, False, True),
        },
    )
    final_model = fit_gru_fixed_epochs(
        final_partitions["fit"],
        len(feature_cols),
        best_epoch,
        batch_size,
        learning_rate,
        device,
        seed=42 + len(plan.oos_folds) + 1,
    )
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
        pd.concat(oos_metadata_parts, ignore_index=True),
        np.concatenate(oos_probability_parts, axis=0),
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
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--sequence-length", type=int, default=DEFAULT_SEQUENCE_LENGTH)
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
