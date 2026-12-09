"""LightGBM-specific prepared-data cache helpers."""

from dataclasses import dataclass
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from trade_ai.config.trading_config import Direction
from trade_ai.logger import logger
from trade_ai.model.features import LGB_MODEL_INPUT_COLUMNS
from trade_ai.model.stock_metadata import STOCK_METADATA
from trade_ai.model.training.trainingDataUtility.common import (
    prepare_directional_training_frame,
)

from ..util import build_market_metadata, date_partition_row_bounds


@dataclass(frozen=True)
class LightGBMTickerCache:
    """Retain one ticker's prepared inputs, labels, and prediction metadata."""

    frame: pd.DataFrame


LightGBMTickerCacheMap = dict[str, LightGBMTickerCache]


@dataclass
class LightGBMPartition:
    """One global, direction-specific partition assembled across tickers."""

    features: pd.DataFrame
    targets: pd.Series
    metadata: pd.DataFrame


def preload_lgb_ticker_cache(
    direction: Direction,
) -> LightGBMTickerCacheMap:
    """Prepare each ticker once and retain its complete prepared frame."""
    ticker_cache: LightGBMTickerCacheMap = {}

    for ticker in STOCK_METADATA:
        ticker_started = perf_counter()
        feature_frame = prepare_directional_training_frame(
            ticker,
            direction,
            model_type="lgb",
        )
        if feature_frame is None:
            logger.warning("Skipping %s: data unavailable.", ticker)
            continue

        # Retain the complete prepared frame so later stages can use its full schema.
        ticker_cache[ticker] = LightGBMTickerCache(frame=feature_frame)
        logger.info(
            "Cached %s LightGBM rows for %s: rows=%d elapsed=%.1fs",
            direction,
            ticker,
            len(feature_frame),
            perf_counter() - ticker_started,
        )

    logger.info(
        "Prepared reusable %s LightGBM data for %d tickers.",
        direction,
        len(ticker_cache),
    )
    return ticker_cache


def collect_lgb_partitions_from_cache(
    ticker_cache: LightGBMTickerCacheMap,
    direction: Direction,
    requests: dict[
        str,
        tuple[pd.Timestamp | None, pd.Timestamp | None, bool, bool],
    ],
) -> dict[str, LightGBMPartition]:
    """Build named row partitions from cached ticker frames without recomputing data.

    Each request is `(start_date, end_date, purge_before_end, keep_metadata)`.
    Boundaries are shared across tickers; rows are not sampled randomly.
    """
    feature_cols = list(LGB_MODEL_INPUT_COLUMNS)
    features_by_name: dict[str, list[pd.DataFrame]] = {name: [] for name in requests}
    targets_by_name: dict[str, list[pd.Series]] = {name: [] for name in requests}
    metadata_by_name: dict[str, list[pd.DataFrame]] = {name: [] for name in requests}
    tickers_by_name: dict[str, set[str]] = {name: set() for name in requests}

    # Reapply each stage's date bounds and label filter to the cached full history.
    for ticker in STOCK_METADATA:
        logger.info("Processing %s feature pipeline for %s...", direction, ticker)
        cached_ticker = ticker_cache.get(ticker)
        if cached_ticker is None:
            continue
        feature_frame = cached_ticker.frame
        timestamps = pd.to_datetime(feature_frame["timestamp"])
        row_indices = np.arange(len(feature_frame))
        labeled_mask = feature_frame["target"].notna().to_numpy()
        for name, (
            start_date,
            end_date,
            purge_before_end,
            keep_metadata,
        ) in requests.items():
            start_row, end_row = date_partition_row_bounds(
                timestamps,
                start_date,
                end_date,
                purge_before_end,
            )
            mask = labeled_mask & (row_indices >= start_row) & (row_indices < end_row)
            selected = feature_frame.loc[mask]
            if selected.empty:
                continue
            tickers_by_name[name].add(ticker)
            features_by_name[name].append(selected[feature_cols])
            targets_by_name[name].append(selected["target"].astype(int) + 1)
            if keep_metadata:
                metadata_by_name[name].append(build_market_metadata(selected, ticker))

    partition: dict[str, LightGBMPartition] = {}
    for name in requests:
        if not features_by_name[name]:
            raise RuntimeError(
                f"No LightGBM rows were available for partition {name!r}"
            )
        features = pd.concat(features_by_name[name], ignore_index=True)
        targets = pd.concat(targets_by_name[name], ignore_index=True)
        metadata = (
            pd.concat(metadata_by_name[name], ignore_index=True)
            if metadata_by_name[name]
            else pd.DataFrame()
        )
        if len(features) != len(targets):
            raise RuntimeError(f"LightGBM {name} features and targets are misaligned")
        if requests[name][3] and len(features) != len(metadata):
            raise RuntimeError(f"LightGBM {name} metadata is misaligned")
        partition[name] = LightGBMPartition(features, targets, metadata)
        logger.info(
            "%s %s partition: rows=%d tickers=%d dates=%d",
            direction,
            name,
            len(features),
            len(tickers_by_name[name]),
            (
                int(pd.to_datetime(metadata["timestamp"]).dt.normalize().nunique())
                if not metadata.empty
                else 0
            ),
        )
    return partition


def make_lgb_loader(
    partition: LightGBMPartition,
    categorical_features: list[str],
    reference: lgb.Dataset | None = None,
) -> lgb.Dataset:
    """Wrap one row partition in the LightGBM training input interface."""
    # Preserve pandas columns and categorical metadata for LightGBM's native dataset.
    return lgb.Dataset(
        partition.features,
        label=partition.targets,
        reference=reference,
        categorical_feature=categorical_features,
    )
