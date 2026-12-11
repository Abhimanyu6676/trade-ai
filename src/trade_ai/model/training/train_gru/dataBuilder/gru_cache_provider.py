from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from trade_ai.config.trading_config import (
    Direction,
)
from trade_ai.logger import logger
from trade_ai.model.stock_metadata import STOCK_METADATA
from trade_ai.model.training.trainingDataUtility.common import (
    build_market_metadata,
    prepare_directional_training_frame,
)

from ...util import date_partition_row_bounds
from ..gru_data_types import GRUDatasetPartition, GRUTickerCache, GRUTickerCacheMap
from ..gru_training_config import GRU_TRAIN_WINDOW_STRIDE
from .gru_sequence_builder import session_dates, valid_window_starts
from .gru_sliding_window_dataset import SlidingWindowDataset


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
                stride=(GRU_TRAIN_WINDOW_STRIDE if name == "fit" else 1),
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
