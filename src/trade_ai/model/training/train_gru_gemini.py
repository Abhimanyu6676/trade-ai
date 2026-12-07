import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import cast

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import ConcatDataset, DataLoader, Dataset, default_collate

from trade_ai.config.trading_config import SCHEMA_VERSION, Direction
from trade_ai.logger import logger
from trade_ai.model.models import GRUTradingBrain
from trade_ai.model.stock_metadata import STOCK_METADATA

from ..features import FEATURE_SCHEMA_VERSION, GRU_MODEL_INPUT_COLUMNS
from .gru_sequence_builder import (
    DEFAULT_SEQUENCE_LENGTH,
    session_dates,
    valid_window_starts,
)
from .labeling import LABEL_SCHEMA_VERSION
from .util import (
    build_market_metadata,
    date_partition_row_bounds,
    eligible_session_dates,
    global_walk_forward_plan,
    load_stock_data,
    prepare_directional_training_frame,
)

MIN_EPOCHS = 5
MAX_EPOCHS = 20
EARLY_STOPPING_PATIENCE = 3
EXPERIMENT_NAME = "train_gru_gemini"
EXPERIMENT_ROOT = (
    Path(__file__).resolve().parents[1] / ".run_cache" / "experiments" / EXPERIMENT_NAME
)
PREDICTION_COLUMNS = ("p_stop", "p_timeout", "p_take_profit")
KEY_COLUMNS = ("ticker", "timestamp")
MARKET_COLUMNS = ("close", "ATR_14_1m", "Vol_Ratio_10_30_1m")
PROVENANCE_COLUMNS = ("fold_id", "model_training_cutoff")
TRAIN_WINDOW_STRIDE = 4
GEMINI_MIN_BATCH_SIZE = 2048
GEMINI_CPU_WORKERS = 2


def _select_cpu_amp_dtype() -> torch.dtype | None:
    """Return torch.bfloat16 only when the CPU supports hardware AMX/AVX512 BF16."""
    if torch.cuda.is_available():
        return None
    # 1. Check PyTorch's native CPU capability flag (PyTorch 2.2+)
    is_amx_bf16 = getattr(
        getattr(torch._C, "_cpu", None), "_is_amx_bf16_supported", None
    )
    if callable(is_amx_bf16) and is_amx_bf16():
        return torch.bfloat16
    # 2. Fallback check against Linux /proc/cpuinfo flags
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            flags = cpuinfo.read()
        if "amx_bf16" in flags or "avx512_bf16" in flags:
            return torch.bfloat16
    except OSError:
        pass
    return None


CPU_AMP_DTYPE = _select_cpu_amp_dtype()


def _atomic_torch_save(checkpoint: dict[str, object], path: Path) -> None:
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


def _sha256_file(path: Path) -> str:
    """Hash one experiment checkpoint for its isolated prediction manifest."""
    # Read in bounded chunks so even larger checkpoints do not require a second
    # full-size in-memory copy after the model has been saved.
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for block in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    """Write experiment metadata atomically beside its prediction CSV."""
    # Keep comparison manifests complete if the process stops during a write.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as temporary_file:
            temporary_path = temporary_file.name
            json.dump(payload, temporary_file, indent=2)
            temporary_file.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _write_experiment_predictions(
    direction: Direction,
    checkpoint_path: Path,
    metadata: pd.DataFrame,
    probabilities: np.ndarray,
    partition: str,
) -> Path:
    """Persist one isolated OOS or final stream for later model comparison."""
    # Validate the prediction contract before creating any experiment artifacts.
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != 3 or len(probs) != len(metadata):
        raise ValueError("Prediction probabilities must have shape (rows, 3)")
    if (
        not np.isfinite(probs).all()
        or (probs < 0).any()
        or (probs > 1).any()
        or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    ):
        raise ValueError("Prediction probability rows must be finite and sum to 1")

    # Preserve the shared PPO comparison schema while writing outside production paths.
    expected_columns = (*KEY_COLUMNS, *MARKET_COLUMNS, *PROVENANCE_COLUMNS)
    missing = set(expected_columns).difference(metadata.columns)
    if missing:
        raise ValueError(f"OOS metadata is missing columns: {sorted(missing)}")
    frame = metadata[list(expected_columns)].copy().reset_index(drop=True)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"]).astype(str)
    frame["ticker"] = frame["ticker"].astype(str).str.upper()
    for index, column in enumerate(PREDICTION_COLUMNS):
        frame[column] = probs[:, index]
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    frame = frame.sort_values(["ticker", "timestamp"], kind="stable")
    if frame.empty:
        raise ValueError("Prediction data is empty after removing invalid rows")
    if frame.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError("Prediction rows contain duplicate ticker/timestamp keys")

    # Store each variant under its own directory so comparisons cannot overwrite
    # the production GRU checkpoint or the shared PPO prediction streams.
    output_path = EXPERIMENT_ROOT / direction / f"{direction}_gru_{partition}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with NamedTemporaryFile(
            "w", encoding="utf-8", newline="", dir=output_path.parent, delete=False
        ) as temporary_file:
            temporary_path = temporary_file.name
            frame.to_csv(temporary_file, index=False)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)

    # Tie the comparison stream to the exact isolated checkpoint that produced it.
    _atomic_write_json(
        Path(f"{output_path}.schema.json"),
        {
            "trading_schema_version": SCHEMA_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "label_schema_version": LABEL_SCHEMA_VERSION,
            "direction": direction,
            "family": "gru",
            "partition": partition,
            "checkpoint_sha256": _sha256_file(checkpoint_path),
            "rows": len(frame),
            "class_order": [-1, 0, 1],
            "experiment": EXPERIMENT_NAME,
        },
    )
    return output_path


@dataclass(frozen=True)
class GRUBatch:
    """Carry one vectorized batch through DataLoader without per-row collation."""

    features: torch.Tensor
    targets: torch.Tensor


@dataclass(frozen=True)
class GRUTickerCache:
    """Keep only the reusable arrays needed to rebuild every GRU date split."""

    features: torch.Tensor
    targets: np.ndarray
    session_dates: np.ndarray
    timestamps: pd.Series
    metadata_frame: pd.DataFrame
    valid_starts: np.ndarray


# --- 2. Memory-Efficient Sliding Window Dataset ---
class SlidingWindowDataset(Dataset):
    """Generates sliding time-series windows on-the-fly to prevent memory overflow."""

    def __init__(
        self,
        features_np: np.ndarray | torch.Tensor,
        targets_np: np.ndarray,
        session_dates_np: np.ndarray,
        sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
        valid_starts: np.ndarray | None = None,
        stride: int = 1,
    ):
        """Prepare labeled endpoints with an optional fit-only sampling stride."""
        # Reuse cached float32 inputs where possible to avoid copying ticker features.
        self.features = (
            features_np
            if isinstance(features_np, torch.Tensor)
            else torch.tensor(features_np, dtype=torch.float32)
        )
        self.targets = torch.tensor(targets_np, dtype=torch.float32)
        self.seq_len = sequence_length
        if stride < 1:
            raise ValueError("stride must be at least 1")
        if len(session_dates_np) != len(self.features):
            raise ValueError("session dates must align with feature rows")
        # Reuse the ticker's session-safe starts when a run-level cache supplies them.
        window_starts = (
            valid_window_starts(session_dates_np, sequence_length)
            if valid_starts is None
            else valid_starts
        )
        target_indices = window_starts + sequence_length - 1
        labeled_windows = np.isfinite(targets_np[target_indices])
        eligible_starts = window_starts[labeled_windows]
        # Subsample only fit endpoints; validation and forecast rows retain every minute.
        self.window_starts = (
            eligible_starts[::stride] if stride > 1 else eligible_starts
        )
        # Resolve class indices once so DataLoader workers do not recast every label.
        self.target_indices = self.window_starts + self.seq_len - 1
        self.encoded_targets = (
            self.targets[torch.as_tensor(self.target_indices, dtype=torch.long)].to(
                torch.long
            )
            + 1
        )

    def class_counts(self) -> dict[int, int]:
        """Count label classes represented by this dataset's sequences."""
        labels = self.encoded_targets.numpy()
        counts = np.bincount(labels, minlength=3)
        return {-1: int(counts[0]), 0: int(counts[1]), 1: int(counts[2])}

    def __len__(self) -> int:
        """Return the number of labeled sequence endpoints in this partition."""
        return len(self.window_starts)

    def __getitem__(self, idx: int):
        """Return one feature window and its pre-encoded three-class target."""
        # A sequence ends at the target row and never crosses a session boundary.
        start_idx = int(self.window_starts[idx])
        # Return the pre-encoded class index with its original time-series window.
        return self.features[
            start_idx : start_idx + self.seq_len
        ], self.encoded_targets[idx]

    def __getitems__(self, indices: list[int]) -> GRUBatch:
        """Gather a requested minibatch with one tensor index operation."""
        # Preserve the sampler's index order and build the same session-safe windows.
        selected_starts = self.window_starts[np.asarray(indices, dtype=np.int64)]
        start_tensor = torch.as_tensor(selected_starts, dtype=torch.long)
        offsets = torch.arange(self.seq_len, dtype=torch.long)
        feature_indices = start_tensor.unsqueeze(1) + offsets.unsqueeze(0)
        batch_features = self.features[feature_indices]
        batch_targets = self.encoded_targets[torch.as_tensor(indices, dtype=torch.long)]
        return GRUBatch(batch_features, batch_targets)


GRUDatasetPartition = dict[str, tuple[SlidingWindowDataset, pd.DataFrame]]
GRUTickerCacheMap = dict[str, GRUTickerCache]


def _collate_gru_samples(
    samples: GRUBatch | list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return vectorized batches directly and retain a safe legacy fallback."""
    # Newer PyTorch DataLoaders pass the result of __getitems__ as one object.
    if isinstance(samples, GRUBatch):
        return samples.features, samples.targets
    # Older fetchers provide one sample tuple per index; their values stay unchanged.
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        default_collate(samples),
    )


def _make_gru_loader(
    partition: GRUDatasetPartition,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    """Combine ticker datasets into the larger Gemini experiment batches."""
    # Keep ticker order stable before the optional global sampler shuffles fit rows.
    datasets = [
        partition[ticker][0]
        for ticker in sorted(partition)
        if len(partition[ticker][0]) > 0
    ]
    if not datasets:
        raise RuntimeError("Cannot build a GRU loader from an empty partition")

    # Use CPU workers only for the C3 CPU experiment and retain them across epochs.
    worker_count = GEMINI_CPU_WORKERS if device.type == "cpu" else 0
    return DataLoader(
        ConcatDataset(datasets),
        batch_size=max(batch_size, GEMINI_MIN_BATCH_SIZE),
        shuffle=shuffle,
        drop_last=False,
        num_workers=worker_count,
        persistent_workers=worker_count > 0,
        collate_fn=_collate_gru_samples,
    )


def _forward_and_loss(
    model: nn.Module,
    batch_X: torch.Tensor,
    batch_y: torch.Tensor,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one training or validation batch with CPU bfloat16 autocast when available."""
    # Keep parameters and optimizer state in float32 while autocast selects eligible CPU ops.
    use_cpu_amp = device.type == "cpu" and CPU_AMP_DTYPE is not None
    if device.type == "cpu":
        with torch.amp.autocast(
            device_type="cpu",
            dtype=CPU_AMP_DTYPE or torch.bfloat16,
            enabled=use_cpu_amp,
        ):
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
        return logits, loss

    # Non-CPU devices retain the source trainer's float32 execution path.
    logits = model(batch_X)
    return logits, criterion(logits, batch_y)


def _forward_logits(
    model: nn.Module,
    batch_X: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Run prediction with the same experimental CPU autocast mode as training."""
    use_cpu_amp = device.type == "cpu" and CPU_AMP_DTYPE is not None
    if device.type == "cpu":
        with torch.amp.autocast(
            device_type="cpu",
            dtype=CPU_AMP_DTYPE or torch.bfloat16,
            enabled=use_cpu_amp,
        ):
            return model(batch_X).float()
    return model(batch_X)


def _preload_gru_ticker_cache(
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


def _collect_gru_partitions_from_cache(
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
            metadata = pd.DataFrame()
            if include_metadata:
                target_indices = dataset.window_starts + sequence_length - 1
                metadata = build_market_metadata(
                    cached.metadata_frame,
                    ticker,
                    target_indices,
                )
            partitions[name][ticker] = (dataset, metadata)

    for name, partition in partitions.items():
        logger.info(
            "%s GRU partition %s: sequences=%d tickers=%d",
            direction,
            name,
            sum(len(dataset) for dataset, _ in partition.values()),
            len(partition),
        )
    return partitions


def _fit_gru_fixed_epochs(
    train_partition: GRUDatasetPartition,
    input_dim: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    seed: int,
) -> GRUTradingBrain:
    """Fit a fresh GRU for a fixed epoch count on all available train tickers."""
    torch.manual_seed(seed)
    model = GRUTradingBrain(
        input_dim=input_dim, hidden_dim=64, num_layers=2, num_classes=3
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    loader = _make_gru_loader(train_partition, batch_size, True, device)
    for epoch in range(epochs):
        # Shuffle windows from all tickers together for the large-batch experiment.
        model.train()
        epoch_started = perf_counter()
        total_loss = 0.0
        total_samples = 0
        for batch_index, (batch_X, batch_y) in enumerate(loader, start=1):
            batch_X = batch_X.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            _, loss = _forward_and_loss(model, batch_X, batch_y, criterion, device)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_y)
            total_samples += len(batch_y)
            # Emit periodic progress so a long fold refit remains observable.
            if batch_index % 25 == 0:
                logger.info(
                    "GRU refit epoch %d/%d: batches=%d sequences=%d elapsed=%.1fs",
                    epoch + 1,
                    epochs,
                    batch_index,
                    total_samples,
                    perf_counter() - epoch_started,
                )
        if not total_samples:
            raise RuntimeError("GRU refit has no labeled training sequences")
        logger.info(
            "Fixed-epoch GRU refit epoch %d/%d: loss=%.4f sequences=%d",
            epoch + 1,
            epochs,
            total_loss / total_samples,
            total_samples,
        )
    model.eval()
    return model


def _predict_gru_partition(
    model: GRUTradingBrain,
    partition: GRUDatasetPartition,
    batch_size: int,
    device: torch.device,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return probabilities and endpoint metadata in matching ticker order."""
    metadata_parts: list[pd.DataFrame] = []
    probability_parts: list[np.ndarray] = []
    model.eval()
    loader = _make_gru_loader(partition, batch_size, False, device)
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


def _evaluate_dataset(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, int, int]:
    """Return sample-weighted cross-entropy, correct predictions, and count."""
    total_loss = 0.0
    correct = 0
    sample_count = 0
    model.eval()
    with torch.no_grad():
        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            logits, loss = _forward_and_loss(
                model,
                batch_X,
                batch_y,
                criterion,
                device,
            )
            total_loss += loss.item() * len(batch_y)
            correct += int((logits.argmax(dim=1) == batch_y).sum().item())
            sample_count += len(batch_y)
    return (
        total_loss / sample_count if sample_count else float("nan"),
        correct,
        sample_count,
    )


# --- 3. Main GRU Training Pipeline ---
def train_gru_model(
    direction: Direction = "long",
    epochs: int = MAX_EPOCHS,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    batch_size: int = 2048,
    learning_rate: float = 0.001,
):
    """Select GRU epochs, create expanding OOS forecasts, then refit for inference."""
    if not MIN_EPOCHS <= epochs <= MAX_EPOCHS:
        raise ValueError(f"epochs must be between {MIN_EPOCHS} and {MAX_EPOCHS}")
    if sequence_length < 1 or batch_size < 1:
        raise ValueError("sequence_length and batch_size must be at least 1")

    # Keep experiment artifacts separate from the checkpoint used by inference.
    model_path = EXPERIMENT_ROOT / direction / "gru_model.pth"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        # Reserve some CPU capacity for the two data-loader workers.
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    logger.info(
        "Initializing %s GRU training pipeline on device: %s", direction, device
    )

    tickers = list(STOCK_METADATA.keys())
    feature_cols = list(GRU_MODEL_INPUT_COLUMNS)
    torch.manual_seed(42)
    model = GRUTradingBrain(
        input_dim=len(feature_cols), hidden_dim=64, num_layers=2, num_classes=3
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    best_validation_loss = float("inf")
    best_epoch = 0
    criterion = nn.CrossEntropyLoss()

    # One shared date plan covers all tickers; ticker rows are never randomized
    # into different time periods.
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
    ticker_cache = _preload_gru_ticker_cache(
        direction,
        feature_cols,
        sequence_length,
    )
    selector_partitions = _collect_gru_partitions_from_cache(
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
    train_loader = _make_gru_loader(selector_train, batch_size, True, device)
    validation_loader = _make_gru_loader(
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
            logits, loss = _forward_and_loss(model, batch_X, batch_y, criterion, device)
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
        val_loss, val_correct, val_samples = _evaluate_dataset(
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
        fold_partitions = _collect_gru_partitions_from_cache(
            ticker_cache,
            direction,
            sequence_length,
            {
                "fit": (None, fold_start, True, False),
                "oos": (fold_start, fold_end, False, True),
            },
        )
        fold_model = _fit_gru_fixed_epochs(
            fold_partitions["fit"],
            len(feature_cols),
            best_epoch,
            batch_size,
            learning_rate,
            device,
            seed=42 + fold_index,
        )
        fold_metadata, fold_probabilities = _predict_gru_partition(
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

    final_partitions = _collect_gru_partitions_from_cache(
        ticker_cache,
        direction,
        sequence_length,
        {
            "fit": (None, plan.final_holdout_start, True, False),
            "final": (plan.final_holdout_start, None, False, True),
        },
    )
    final_model = _fit_gru_fixed_epochs(
        final_partitions["fit"],
        len(feature_cols),
        best_epoch,
        batch_size,
        learning_rate,
        device,
        seed=42 + len(plan.oos_folds) + 1,
    )
    _atomic_torch_save(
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
    final_metadata, final_probabilities = _predict_gru_partition(
        final_model,
        final_partitions["final"],
        batch_size,
        device,
    )
    final_metadata["fold_id"] = "final_holdout"
    final_metadata["model_training_cutoff"] = (
        plan.final_holdout_start.date().isoformat()
    )

    oos_path = _write_experiment_predictions(
        direction,
        model_path,
        pd.concat(oos_metadata_parts, ignore_index=True),
        np.concatenate(oos_probability_parts, axis=0),
        partition="oos",
    )
    final_path = _write_experiment_predictions(
        direction,
        model_path,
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
        "Saved Gemini GRU comparison streams: oos=%s final=%s",
        oos_path,
        final_path,
    )
    # Release the run-level feature cache after all prediction streams are persisted.
    del final_partitions, final_model, ticker_cache


def main() -> None:
    """Run one isolated Gemini GRU direction from the command line."""
    # Require an explicit side so an experiment cannot silently overwrite the other side.
    parser = argparse.ArgumentParser(
        description="Train the Gemini-optimized GRU experiment variant."
    )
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
