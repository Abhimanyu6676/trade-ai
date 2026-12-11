from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from trade_ai.logger import logger
from trade_ai.model.models import GRUTradingBrain

from .helper import forward_and_loss


@dataclass
class processEpochBatchReturn_t:
    """Hold sample-weighted metrics produced by one complete training epoch."""

    total_loss: float
    train_correct: int | None
    total_samples: int


def process_epoch_batch(
    train_partition: DataLoader,
    device: torch.device,
    optimizer: optim.Adam,
    model: GRUTradingBrain,
    criterion: nn.CrossEntropyLoss,
    epoch_index: int,
    total_epochs: int,
    stage: Literal["selector", "OOS", "final-fit"],
) -> processEpochBatchReturn_t:
    """Train one complete loader epoch and return its accumulated metrics."""
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    model.train()
    epoch_started = perf_counter()
    for batch_index, (batch_X, batch_y) in enumerate(train_partition, start=1):
        batch_X = batch_X.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits, loss = forward_and_loss(model, batch_X, batch_y, criterion, device)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch_y)
        if stage == "selector":
            total_correct += int((logits.argmax(dim=1) == batch_y).sum().item())
        total_samples += len(batch_y)
        # Emit periodic progress so a long fold refit remains observable.
        if batch_index % 25 == 0:
            if stage == "selector":
                # Long epochs report periodic progress even with global batching.
                logger.info(
                    "Epoch %d/%d train progress: batches=%d sequences=%d elapsed=%.1fs",
                    epoch_index + 1,
                    total_epochs,
                    batch_index,
                    total_samples,
                    perf_counter() - epoch_started,
                )
            else:
                # Emit periodic progress so a long fold refit remains observable.
                logger.info(
                    "GRU refit epoch %d/%d: batches=%d sequences=%d elapsed=%.1fs",
                    epoch_index + 1,
                    total_epochs,
                    batch_index,
                    total_samples,
                    perf_counter() - epoch_started,
                )
    if total_samples == 0:
        # Keep the selector and refit failure messages specific to their stage.
        if stage == "selector":
            raise RuntimeError(
                f"No valid GRU training sequences in epoch {epoch_index + 1}."
            )
        raise RuntimeError("GRU refit has no labeled training sequences")
    # Keep the selector's training accuracy log while fixed-epoch refits report loss only.
    if stage == "selector":
        logger.info(
            "Epoch %d/%d train: loss=%.4f accuracy=%.3f sequences=%d",
            epoch_index + 1,
            total_epochs,
            total_loss / total_samples,
            total_correct / total_samples,
            total_samples,
        )
    else:
        logger.info(
            "Fixed-epoch GRU refit epoch %d/%d: loss=%.4f sequences=%d",
            epoch_index + 1,
            total_epochs,
            total_loss / total_samples,
            total_samples,
        )
    return processEpochBatchReturn_t(
        total_loss, total_correct if stage == "selector" else None, total_samples
    )


def fit_gru_fixed_epochs(
    train_data: DataLoader,
    input_dim: int,
    epochs: int,
    learning_rate: float,
    device: torch.device,
    seed: int,
    stage: Literal["OOS", "final-fit"] = "final-fit",
) -> GRUTradingBrain:
    """Fit a fresh GRU for a fixed epoch count on all available train tickers."""
    torch.manual_seed(seed)
    model = GRUTradingBrain(
        input_dim=input_dim, hidden_dim=64, num_layers=2, num_classes=3
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        # Shuffle windows from all tickers together in the active large-batch path.
        process_epoch_batch(
            train_data,
            device,
            optimizer,
            model,
            criterion,
            epoch,
            epochs,
            stage,
        )
    model.eval()
    return model
