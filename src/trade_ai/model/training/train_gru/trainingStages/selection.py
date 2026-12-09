"""GRU epoch-selection and validation stage."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from trade_ai.logger import logger
from trade_ai.model.models import GRUTradingBrain
from trade_ai.model.training.train_gru.gru_training_config import (
    EARLY_STOPPING_PATIENCE,
    MIN_EPOCHS,
)
from trade_ai.model.training.train_gru.helper import (
    GRUDatasetPartition,
    evaluate_dataset,
    forward_and_loss,
)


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


def select_n_validate(
    input_dim: int,
    learning_rate: float,
    selector_train_partition: GRUDatasetPartition,
    selector_validation_partition: GRUDatasetPartition,
    selector_train_data: DataLoader,
    selector_validation_data: DataLoader,
    epochs: int,
    device: torch.device,
) -> GRUSelectionResult:
    """Train over epochs, validate each epoch, and return the best epoch count."""

    # DES-1 create the GRU model, Adam optimizer & loss function for every trainable parameter in model
    torch.manual_seed(42)
    model = GRUTradingBrain(
        input_dim=input_dim,
        hidden_dim=64,
        num_layers=2,
        num_classes=3,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    # creates the loss function for this three-class classifier. During training, it compares the model’s raw class scores (logits) with the correct class index and returns a loss: lower means the model assigned a higher score to the correct class.
    # The targets must be integer class indices 0, 1, or 2; the GRU dataset maps labels -1, 0, and 1 to those indices. The optimizer uses this loss to update the model’s weights.
    criterion = nn.CrossEntropyLoss()

    # Compute the baseline once so it is available with the selected epoch metrics.
    class_prior_validation_multi_logloss = _class_prior_validation_multi_logloss(
        selector_train_partition,
        selector_validation_partition,
    )
    logger.info(
        "Class-prior baseline validation_multi_logloss=%.5f",
        class_prior_validation_multi_logloss,
    )

    # DES-1 start epoch loop for GRU
    best_validation_loss = float("inf")
    best_train_multi_logloss = float("inf")
    best_epoch = 0

    # Keep GRU's selector training and validation loop together as one stage.
    for epoch in range(epochs):
        logger.info("--- Starting Epoch %d/%d ---", epoch + 1, epochs)
        train_loss_sum = 0.0
        train_correct = 0
        train_samples = 0

        model.train()
        epoch_started = perf_counter()
        for batch_index, (batch_X, batch_y) in enumerate(selector_train_data, start=1):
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
