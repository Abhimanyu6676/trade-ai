import argparse
import os
from time import perf_counter
from typing import cast

import numpy as np
import pandas as pd
import torch
from torch import nn, optim

from trade_ai.config.trading_config import (
    SCHEMA_VERSION,
    Direction,
    model_artifact_paths,
)
from trade_ai.logger import logger
from trade_ai.model.models import GRUTradingBrain
from trade_ai.model.stock_metadata import STOCK_METADATA

from ...features import FEATURE_SCHEMA_VERSION, GRU_MODEL_INPUT_COLUMNS
from ..labeling import LABEL_SCHEMA_VERSION
from ..rl.oos_data import write_oos_predictions
from ..util import (
    eligible_session_dates,
    global_walk_forward_plan,
    load_stock_data,
)
from .helper import (
    atomic_torch_save,
    collect_gru_partitions_from_cache,
    evaluate_dataset,
    fit_gru_fixed_epochs,
    forward_and_loss,
    make_gru_loader,
    predict_gru_partition,
    preload_gru_ticker_cache,
)
from .training_config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SEQUENCE_LENGTH,
    EARLY_STOPPING_PATIENCE,
    MAX_EPOCHS,
    MIN_EPOCHS,
)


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

    # DES-1 setup DeviceType and thread limits for training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        # Reserve some CPU capacity for the two data-loader workers.
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    logger.info(
        "Initializing %s GRU training pipeline on device: %s", direction, device
    )

    tickers = list(STOCK_METADATA.keys())
    feature_cols = list(GRU_MODEL_INPUT_COLUMNS)

    # DES-1 create the GRU model, Adam optimizer & loss function for every trainable parameter in model
    torch.manual_seed(42)
    model = GRUTradingBrain(
        input_dim=len(feature_cols), hidden_dim=64, num_layers=2, num_classes=3
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    best_validation_loss = float("inf")
    best_epoch = 0
    # creates the loss function for this three-class classifier. During training, it compares the model’s raw class scores (logits) with the correct class index and returns a loss: lower means the model assigned a higher score to the correct class.
    # The targets must be integer class indices 0, 1, or 2; the GRU dataset maps labels -1, 0, and 1 to those indices. The optimizer uses this loss to update the model’s weights.
    criterion = nn.CrossEntropyLoss()

    # DES-1 shared date plan
    # One shared date plan covers all tickers; ticker rows are never randomized
    # into different time periods.
    # The trainer first builds one shared chronological split from dates across all tickers. That keeps each date on the same side of the split for every ticker.
    # The shared split uses the union of dates, For example, with a cutoff after Jan 7:
    #   Ticker	        Training dates	    Validation dates
    #   A (Jan 1–10)        Jan 1–7	            Jan 8–10
    #   B (Jan 3–13)        Jan 3–7	            Jan 8–13
    all_session_dates: set[pd.Timestamp] = set()
    for ticker in tickers:
        logger.info("Collecting eligible session dates for %s...", ticker)
        raw_frame = load_stock_data(ticker)
        if raw_frame is None or raw_frame.empty:
            logger.warning("Skipping %s: data unavailable.", ticker)
            continue
        all_session_dates.update(eligible_session_dates(raw_frame))
    if not all_session_dates:
        raise RuntimeError("No eligible GRU training session dates were prepared.")
    plan = global_walk_forward_plan(all_session_dates)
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
    selector_train = selector_partitions["fit"]
    selector_validation = selector_partitions["validation"]
    if not selector_train or not selector_validation:
        raise RuntimeError("No valid GRU fit and selection datasets were prepared.")

    # Reuse worker pools across epochs and shuffle fit samples globally by ticker.
    train_loader = make_gru_loader(selector_train, batch_size, True, device)
    validation_loader = make_gru_loader(
        selector_validation,
        batch_size,
        False,
        device,
    )
    for epoch in range(epochs):
        logger.info("--- Starting Epoch %d/%d ---", epoch + 1, epochs)
        train_loss_sum = 0.0
        train_correct = 0
        train_samples = 0

        model.train()
        epoch_started = perf_counter()
        for batch_index, (batch_X, batch_y) in enumerate(train_loader, start=1):
            batch_X = batch_X.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, loss = forward_and_loss(model, batch_X, batch_y, criterion, device)
            loss.backward()
            optimizer.step()
            actual_batch_size = len(batch_y)
            train_loss_sum += loss.item() * actual_batch_size
            train_correct += int((logits.argmax(dim=1) == batch_y).sum().item())
            train_samples += actual_batch_size
            # Long epochs report periodic progress even with global batching.
            if batch_index % 25 == 0:
                logger.info(
                    "Epoch %d/%d train progress: batches=%d sequences=%d elapsed=%.1fs",
                    epoch + 1,
                    epochs,
                    batch_index,
                    train_samples,
                    perf_counter() - epoch_started,
                )

        if train_samples:
            logger.info(
                "Epoch %d/%d train: loss=%.4f accuracy=%.3f sequences=%d",
                epoch + 1,
                epochs,
                train_loss_sum / train_samples,
                train_correct / train_samples,
                train_samples,
            )

        if train_samples == 0:
            raise RuntimeError(f"No valid GRU training sequences in epoch {epoch + 1}.")

        # Validation rows select the epoch count; they are not used to score PPO.
        val_loss, val_correct, val_samples = evaluate_dataset(
            model,
            validation_loader,
            criterion,
            device,
        )
        val_loss_sum = val_loss * val_samples
        logger.info(
            "Epoch %d/%d validation: loss=%.4f accuracy=%.3f sequences=%d",
            epoch + 1,
            epochs,
            val_loss,
            val_correct / val_samples if val_samples else 0.0,
            val_samples,
        )

        if val_samples == 0:
            raise RuntimeError("No valid GRU validation sequences were available.")

        train_loss = train_loss_sum / train_samples
        train_accuracy = train_correct / train_samples
        val_loss = val_loss_sum / val_samples
        val_accuracy = val_correct / val_samples
        logger.info(
            "Epoch %d/%d summary: train_loss=%.4f train_accuracy=%.3f "
            "train_sequences=%d val_loss=%.4f val_accuracy=%.3f val_sequences=%d",
            epoch + 1,
            epochs,
            train_loss,
            train_accuracy,
            train_samples,
            val_loss,
            val_accuracy,
            val_samples,
        )

        if val_loss < best_validation_loss:
            best_validation_loss = val_loss
            best_epoch = epoch + 1
            logger.info(
                "Selected GRU epoch %d (validation loss %.4f).",
                best_epoch,
                best_validation_loss,
            )

        if (
            epoch + 1 >= MIN_EPOCHS
            and epoch + 1 - best_epoch >= EARLY_STOPPING_PATIENCE
        ):
            logger.info(
                "Early stopping at epoch %d: validation loss did not improve for "
                "%d epochs; best epoch was %d (loss %.4f).",
                epoch + 1,
                EARLY_STOPPING_PATIENCE,
                best_epoch,
                best_validation_loss,
            )
            break

    if best_epoch == 0:
        raise RuntimeError(
            "GRU training produced no checkpoint; no valid validation result was available."
        )

    logger.info(
        "GRU epoch selection completed: best_epoch=%d validation_loss=%.4f",
        best_epoch,
        best_validation_loss,
    )

    # The selection model and its partitions are no longer needed after best_epoch is chosen.
    del (
        train_loader,
        validation_loader,
        selector_train,
        selector_validation,
        selector_partitions,
        model,
        optimizer,
    )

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
    model_path, _ = model_artifact_paths(direction, "gru")
    model_path.parent.mkdir(parents=True, exist_ok=True)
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
