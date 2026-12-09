"""LightGBM-specific prepared-data cache helpers."""

from dataclasses import dataclass
from time import perf_counter

import pandas as pd

from trade_ai.config.trading_config import Direction
from trade_ai.logger import logger
from trade_ai.model.stock_metadata import STOCK_METADATA
from trade_ai.model.training.trainingDataUtility.common import (
    prepare_directional_training_frame,
)


@dataclass(frozen=True)
class LightGBMTickerCache:
    """Retain one ticker's prepared inputs, labels, and prediction metadata."""

    frame: pd.DataFrame


LightGBMTickerCacheMap = dict[str, LightGBMTickerCache]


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
