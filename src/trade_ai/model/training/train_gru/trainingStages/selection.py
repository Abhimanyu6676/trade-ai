"""GRU epoch-selection and validation stage."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn, optim

from trade_ai.config.trading_config import Direction
from trade_ai.logger import logger
from trade_ai.model.models import GRUTradingBrain
from trade_ai.model.training.train_gru.gru_training_config import (
    GRU_EPOCH_EARLY_STOPPING_PATIENCE,
    GRU_MIN_EPOCHS,
)
from trade_ai.model.training.train_gru.helper import (
    evaluate_dataset,
)

from ...training_types import WalkForwardPlan_t
from ..dataBuilder.gru_cache_provider import collect_gru_partitions_from_cache
from ..dataBuilder.gru_data_loader import make_gru_DataLoader
from ..epoch_utils import process_epoch_batch
from ..gru_data_types import GRUDatasetPartition, GRUTickerCacheMap


@dataclass(frozen=True)
class GRUSelectionResult:
    """Return the selected epoch and comparable selector metrics."""

    best_epoch: int
    train_multi_logloss: float
    validation_multi_logloss: float
    class_prior_validation_multi_logloss: float


def _partition_class_counts(partition: GRUDatasetPartition) -> np.ndarray:
    """Sum stop, timeout, and target counts across ticker sequence datasets."""
    class_counts = np.zeros(3, dtype=np.int64)
    for dataset, _ in partition.values():
        # Keep counts in the model's encoded order: stop, timeout, then target.
        ticker_counts = dataset.class_counts()
        class_counts += (ticker_counts[-1], ticker_counts[0], ticker_counts[1])
    return class_counts


def _class_prior_validation_multi_logloss(
    selector_train_partition: GRUDatasetPartition,
    selector_validation_partition: GRUDatasetPartition,
) -> float:
    """Calculate validation log loss from class priors in the fit partition."""
    # Compare validation loss with constant predictions from the fit class priors.
    train_class_counts = _partition_class_counts(selector_train_partition)
    validation_class_counts = _partition_class_counts(selector_validation_partition)
    train_sample_count = int(train_class_counts.sum())
    validation_sample_count = int(validation_class_counts.sum())
    if train_sample_count == 0 or validation_sample_count == 0:
        raise RuntimeError("GRU selector partitions must contain labeled sequences.")

    train_class_priors = train_class_counts / train_sample_count
    return float(
        -np.dot(
            validation_class_counts,
            np.log(np.clip(train_class_priors, 1e-15, 1.0)),
        )
        / validation_sample_count
    )


def _format_per_label_accuracy(class_confusion: np.ndarray) -> str:
    """Format validation recall and support for each original outcome label."""
    label_names = ((0, "stop-loss"), (1, "timeout"), (2, "target"))
    label_metrics: list[str] = []

    # Compute each label's accuracy among samples whose true label is that class.
    for encoded_label, label_name in label_names:
        class_row = class_confusion[encoded_label]
        support = int(class_row.sum())
        correct = int(class_row[encoded_label])
        accuracy = f"{correct / support:.3f}" if support else "n/a"
        label_metrics.append(f"{label_name}={accuracy} ({correct}/{support})")

    return ", ".join(label_metrics)


def select_n_validate(
    *,
    feature_count: int,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
    direction: Direction,
    ticker_cache: GRUTickerCacheMap,
    WalkForwardPlan: WalkForwardPlan_t,
) -> GRUSelectionResult:
    """Train over epochs, validate each epoch, and return the best epoch count."""

    # DES: create the GRU model, Adam optimizer & loss function for every trainable parameter in model
    torch.manual_seed(42)
    model = GRUTradingBrain(
        input_dim=feature_count,
        hidden_dim=64,
        num_layers=2,
        num_classes=3,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    # DES-1 start epoch loop for GRU

    # DES: prepare training and validation data

    selector_partitions = collect_gru_partitions_from_cache(
        ticker_cache,
        direction,
        sequence_length,
        {
            "fit": (None, WalkForwardPlan.validation_start, True, False),
            "validation": (
                WalkForwardPlan.validation_start,
                WalkForwardPlan.oos_start,
                True,
                False,
            ),
        },
    )

    selector_train_partition = selector_partitions["fit"]
    selector_validation_partition = selector_partitions["validation"]

    selector_train_data = make_gru_DataLoader(
        selector_train_partition, batch_size, True, device
    )

    selector_validation_data = make_gru_DataLoader(
        selector_validation_partition,
        batch_size,
        False,
        device,
    )

    # DES: calculate class_prior_validation_multi_logloss
    class_prior_validation_multi_logloss = _class_prior_validation_multi_logloss(
        selector_train_partition,
        selector_validation_partition,
    )
    logger.info(
        "Class-prior baseline validation_multi_logloss=%.5f",
        class_prior_validation_multi_logloss,
    )

    # DES: run epoch loop

    best_validation_loss = float("inf")
    best_train_multi_logloss = float("inf")
    best_epoch = 0

    # Keep GRU's selector training and validation loop together as one stage.
    for epoch in range(epochs):
        logger.info("--- Starting Epoch %d/%d ---", epoch + 1, epochs)
        train_metrics = process_epoch_batch(
            selector_train_data,
            device,
            optimizer,
            model,
            criterion,
            epoch,
            epochs,
            stage="selector",
        )
        train_loss_sum = train_metrics.total_loss
        train_samples = train_metrics.total_samples
        if train_metrics.train_correct is None:
            raise RuntimeError(
                "GRU selector epoch did not calculate training accuracy."
            )
        train_correct = train_metrics.train_correct

        # Validation rows select the epoch count; they are not used to score PPO.
        val_loss, val_correct, val_samples, val_class_confusion = evaluate_dataset(
            model,
            selector_validation_data,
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

        # Report class-wise validation accuracy with its correct and total counts.
        logger.info(
            "Epoch %d/%d validation per-label accuracy: %s",
            epoch + 1,
            epochs,
            _format_per_label_accuracy(val_class_confusion),
        )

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
            best_train_multi_logloss = train_loss
            best_epoch = epoch + 1
            logger.info(
                "Selected GRU epoch %d (validation loss %.4f).",
                best_epoch,
                best_validation_loss,
            )

        if (
            epoch + 1 >= GRU_MIN_EPOCHS
            and epoch + 1 - best_epoch >= GRU_EPOCH_EARLY_STOPPING_PATIENCE
        ):
            logger.info(
                "Early stopping at epoch %d: validation loss did not improve for "
                "%d epochs; best epoch was %d (loss %.4f).",
                epoch + 1,
                GRU_EPOCH_EARLY_STOPPING_PATIENCE,
                best_epoch,
                best_validation_loss,
            )
            break

    if best_epoch == 0:
        raise RuntimeError(
            "GRU training produced no checkpoint; "
            "no valid validation result was available."
        )

    logger.info(
        "GRU epoch selection completed: best_epoch=%d validation_loss=%.4f",
        best_epoch,
        best_validation_loss,
    )
    logger.info(
        "GRU selector metrics: train_multi_logloss=%.5f "
        "validation_multi_logloss=%.5f "
        "class_prior_validation_multi_logloss=%.5f",
        best_train_multi_logloss,
        best_validation_loss,
        class_prior_validation_multi_logloss,
    )
    return GRUSelectionResult(
        best_epoch=best_epoch,
        train_multi_logloss=best_train_multi_logloss,
        validation_multi_logloss=best_validation_loss,
        class_prior_validation_multi_logloss=class_prior_validation_multi_logloss,
    )
