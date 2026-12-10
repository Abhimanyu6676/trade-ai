"""Runtime capability helpers shared by the active GRU trainer."""

import torch

# DES-1 CPU type selector helper functions


def _select_cpu_amp_dtype() -> torch.dtype | None:
    """Return bfloat16 only when CPU hardware support is detected."""
    # CUDA training uses its own autocast policy rather than the CPU capability.
    if torch.cuda.is_available():
        return None

    # Prefer PyTorch's native capability check when the installed version exposes it.
    is_amx_bf16 = getattr(
        getattr(torch._C, "_cpu", None), "_is_amx_bf16_supported", None
    )
    if callable(is_amx_bf16) and is_amx_bf16():
        return torch.bfloat16

    # Fall back to Linux CPU flags for builds without the native capability helper.
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            flags = cpuinfo.read()
        if "amx_bf16" in flags or "avx512_bf16" in flags:
            return torch.bfloat16
    except OSError:
        pass

    return None


def _select_cuda_amp_dtype() -> torch.dtype | None:
    """Return bfloat16 when CUDA hardware supports native bf16."""
    if not torch.cuda.is_available():
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None


CPU_AMP_DTYPE = _select_cpu_amp_dtype()
CUDA_AMP_DTYPE = _select_cuda_amp_dtype()


def amp_dtype_for_device(device: torch.device) -> torch.dtype | None:
    """Return the hardware-supported autocast dtype for the target device."""
    if device.type == "cpu":
        return CPU_AMP_DTYPE
    if device.type == "cuda":
        return CUDA_AMP_DTYPE
    return None


# DES-2 GRU training helper functions

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Literal, cast

import numpy as np
import pandas as pd
from torch import nn, optim
from torch.utils.data import DataLoader, default_collate

from trade_ai.config.trading_config import (
    Direction,
)
from trade_ai.logger import logger
from trade_ai.model.models import GRUTradingBrain
from trade_ai.model.stock_metadata import STOCK_METADATA
from trade_ai.model.training.trainingDataUtility.common import (
    prepare_directional_training_frame,
)

from ..util import (
    build_market_metadata,
    date_partition_row_bounds,
)
from .concat_sliding_window_dataset import ConcatSlidingWindowDataset
from .gru_sequence_builder import (
    session_dates,
    valid_window_starts,
)
from .gru_training_config import (
    GRU_CPU_WORKERS,
    GRU_MIN_BATCH_SIZE,
    TRAIN_WINDOW_STRIDE,
)
from .sliding_window_dataset import GRUBatch, SlidingWindowDataset


def atomic_torch_save(checkpoint: dict[str, object], path: Path) -> None:
    """Save a GRU checkpoint in place only after serialization completes."""
    temporary_path: str | None = None
    try:
        with NamedTemporaryFile(
            suffix=path.suffix,
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


@dataclass(frozen=True)
class GRUTickerCache:
    """Keep only the reusable arrays needed to rebuild every GRU date split."""

    features: torch.Tensor
    targets: np.ndarray
    session_dates: np.ndarray
    timestamps: pd.Series
    metadata_frame: pd.DataFrame
    valid_starts: np.ndarray


GRUDatasetPartition = dict[str, tuple[SlidingWindowDataset, pd.DataFrame]]
GRUTickerCacheMap = dict[str, GRUTickerCache]


def _collate_gru_samples(
    samples: GRUBatch | list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return vectorized batches directly and retain a safe legacy fallback."""
    # The custom concatenating dataset returns a complete batch from __getitems__.
    if isinstance(samples, GRUBatch):
        return samples.features, samples.targets
    # Older fetchers provide one sample tuple per index; their values stay unchanged.
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        default_collate(samples),
    )


def make_gru_loader(
    partition: GRUDatasetPartition,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    """Combine ticker datasets into large, globally shuffled GRU batches."""
    # Keep ticker order stable before the optional global sampler shuffles fit rows.
    datasets = [
        partition[ticker][0]
        for ticker in sorted(partition)
        if len(partition[ticker][0]) > 0
    ]
    if not datasets:
        raise RuntimeError("Cannot build a GRU loader from an empty partition")

    # Reuse a small worker pool across epochs when training on CPU.
    worker_count = GRU_CPU_WORKERS if device.type == "cpu" else 0
    use_cuda = device.type == "cuda"
    return DataLoader(
        # Route global sampler indices through each ticker's vectorized batch fetch.
        ConcatSlidingWindowDataset(datasets),
        batch_size=max(batch_size, GRU_MIN_BATCH_SIZE),
        shuffle=shuffle,
        drop_last=False,
        num_workers=worker_count,
        persistent_workers=worker_count > 0,
        pin_memory=use_cuda,
        collate_fn=_collate_gru_samples,
    )


def forward_and_loss(
    model: nn.Module,
    batch_X: torch.Tensor,
    batch_y: torch.Tensor,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one training or validation batch with CPU bfloat16 autocast when available."""
    # Keep parameters and optimizer state in float32 while autocast selects eligible CPU ops.
    amp_dtype = amp_dtype_for_device(device)
    if amp_dtype is not None:
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=True,
        ):
            logits = model(batch_X)
            loss = criterion(logits.float(), batch_y)
        return logits, loss

    # Non-CPU devices retain the source trainer's float32 execution path.
    logits = model(batch_X)
    return logits, criterion(logits, batch_y)


def _forward_logits(
    model: nn.Module,
    batch_X: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Run prediction with the same CPU autocast mode used by this trainer."""
    amp_dtype = amp_dtype_for_device(device)
    if amp_dtype is not None:
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=True,
        ):
            return model(batch_X).float()
    return model(batch_X)


def preload_gru_ticker_cache(
    direction: Direction,
    feature_cols: list[str],
    sequence_length: int,
) -> GRUTickerCacheMap:
    """Prepare each ticker once and retain compact arrays for every date split."""
    ticker_cache: GRUTickerCacheMap = {}
    for ticker in STOCK_METADATA:
        ticker_started = perf_counter()
        feature_frame = prepare_directional_training_frame(
            ticker,
            direction,
            model_type="gru",
        )
        if feature_frame is None:
            logger.warning("Skipping %s: data unavailable.", ticker)
            continue

        # Keep model inputs, labels, timestamps, and PPO fields, then release the full frame.
        clean_frame = feature_frame.dropna(subset=["timestamp"])
        feature_array = clean_frame[feature_cols].to_numpy(dtype=np.float32)
        target_array = pd.to_numeric(clean_frame["target"], errors="coerce").to_numpy(
            dtype=np.float32
        )
        dates_array = session_dates(clean_frame["timestamp"])
        timestamps = pd.to_datetime(clean_frame["timestamp"])
        metadata_frame = clean_frame[
            ["timestamp", "close", "ATR_14_1m", "Vol_Ratio_10_30_1m"]
        ].copy()
        features_tensor = torch.tensor(feature_array, dtype=torch.float32)
        valid_starts = valid_window_starts(dates_array, sequence_length)
        ticker_cache[ticker] = GRUTickerCache(
            features=features_tensor,
            targets=target_array,
            session_dates=dates_array,
            timestamps=timestamps,
            metadata_frame=metadata_frame,
            valid_starts=valid_starts,
        )
        logger.info(
            "Cached %s GRU rows for %s: rows=%d windows=%d elapsed=%.1fs",
            direction,
            ticker,
            len(target_array),
            len(valid_starts),
            perf_counter() - ticker_started,
        )
        del feature_frame, clean_frame, feature_array

    logger.info(
        "Prepared reusable %s GRU data for %d tickers.",
        direction,
        len(ticker_cache),
    )
    return ticker_cache


def collect_gru_partitions_from_cache(
    ticker_cache: GRUTickerCacheMap,
    direction: Direction,
    sequence_length: int,
    requests: dict[
        str,
        tuple[pd.Timestamp | None, pd.Timestamp | None, bool, bool],
    ],
) -> dict[str, GRUDatasetPartition]:
    """Build date partitions from cached ticker data without recalculating features."""
    partitions: dict[str, GRUDatasetPartition] = {name: {} for name in requests}
    dates_by_name: dict[str, set[date]] = {name: set() for name in requests}
    for ticker, cached in ticker_cache.items():
        # Reapply the exact row bounds and fit purge used by the original collector.
        row_indices = np.arange(len(cached.targets))
        for name, (
            start_date,
            end_date,
            purge_before_end,
            include_metadata,
        ) in requests.items():
            start_row, end_row = date_partition_row_bounds(
                cached.timestamps,
                start_date,
                end_date,
                purge_before_end,
            )
            selected_targets = cached.targets.copy()
            selected_targets[
                (row_indices < start_row)
                | (row_indices >= end_row)
                | ~np.isfinite(selected_targets)
            ] = np.nan
            dataset = SlidingWindowDataset(
                cached.features,
                selected_targets,
                cached.session_dates,
                sequence_length,
                valid_starts=cached.valid_starts,
                stride=(TRAIN_WINDOW_STRIDE if name == "fit" else 1),
            )
            if not len(dataset):
                continue
            # Count dates from the sequence endpoint rows represented in this partition.
            target_indices = dataset.window_starts + sequence_length - 1
            dates_by_name[name].update(cached.session_dates[target_indices])
            metadata = pd.DataFrame()
            if include_metadata:
                metadata = build_market_metadata(
                    cached.metadata_frame,
                    ticker,
                    target_indices,
                )
            partitions[name][ticker] = (dataset, metadata)

    for name, partition in partitions.items():
        if not partition:
            raise RuntimeError(
                f"No valid {direction} GRU sequences were available "
                f"for partition {name!r}"
            )
        logger.info(
            "%s GRU partition %s: sequences=%d tickers=%d dates=%d",
            direction,
            name,
            sum(len(dataset) for dataset, _ in partition.values()),
            len(partition),
            len(dates_by_name[name]),
        )
    return partitions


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


def predict_gru_partition(
    model: GRUTradingBrain,
    partition: GRUDatasetPartition,
    batch_size: int,
    device: torch.device,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return probabilities and endpoint metadata in matching ticker order."""
    metadata_parts: list[pd.DataFrame] = []
    probability_parts: list[np.ndarray] = []
    model.eval()
    loader = make_gru_loader(partition, batch_size, False, device)
    # Metadata uses the same sorted ticker order as ConcatDataset above.
    for ticker in sorted(partition):
        metadata = partition[ticker][1]
        if not metadata.empty:
            metadata_parts.append(metadata)
    with torch.inference_mode():
        for batch_index, (batch_X, _) in enumerate(loader, start=1):
            batch_X = batch_X.to(device, non_blocking=True)
            logits = _forward_logits(model, batch_X, device)
            probabilities = torch.softmax(logits.float(), dim=1)
            probability_parts.append(probabilities.cpu().numpy())
            if batch_index % 25 == 0:
                logger.info("GRU prediction progress: batches=%d", batch_index)
    if not metadata_parts:
        raise RuntimeError("GRU prediction partition produced no sequences")
    return (
        pd.concat(metadata_parts, ignore_index=True),
        np.concatenate(probability_parts, axis=0),
    )


def evaluate_dataset(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, int, int, np.ndarray]:
    """Return loss, overall accuracy counts, and a true-vs-predicted class matrix."""
    total_loss = 0.0
    correct = 0
    sample_count = 0
    # Rows are true encoded labels and columns are predicted encoded labels.
    class_confusion = torch.zeros((3, 3), dtype=torch.int64, device=device)
    model.eval()
    with torch.no_grad():
        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            logits, loss = forward_and_loss(
                model,
                batch_X,
                batch_y,
                criterion,
                device,
            )
            predicted = logits.argmax(dim=1)
            total_loss += loss.item() * len(batch_y)
            correct += int((predicted == batch_y).sum().item())
            # Accumulate all class pairs on-device, then transfer the matrix once.
            encoded_pairs = batch_y * 3 + predicted
            class_confusion += torch.bincount(
                encoded_pairs, minlength=9
            ).reshape(3, 3)
            sample_count += len(batch_y)
    return (
        total_loss / sample_count if sample_count else float("nan"),
        correct,
        sample_count,
        class_confusion.cpu().numpy(),
    )
