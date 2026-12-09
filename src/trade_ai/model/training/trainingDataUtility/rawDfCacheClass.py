from collections.abc import Mapping
from types import MappingProxyType

import pandas as pd

from trade_ai.logger import logger
from trade_ai.model.stock_metadata import STOCK_METADATA

from ..util import load_stock_data


class _rawDataFrameCacheClass:
    """Cache shared source frames and provide consumers with isolated copies.

    Consumers receive deep copies, so edits cannot alter the cached source frame
    used by other training stages.
    NOTE: But ensure that no one is accessing and altering/modifying the original copy
    """

    _rawDF: Mapping[str, pd.DataFrame]

    def __init__(self):
        logger.info("This is RawDfCacheClass")
        raw_dataframes: dict[str, pd.DataFrame] = {}
        tickers = list(STOCK_METADATA.keys())

        for ticker in tickers:
            logger.info("Loading raw_frame from CSV for %s...", ticker)
            raw_frame = load_stock_data(ticker)
            if raw_frame is None or raw_frame.empty:
                logger.warning("Skipping %s: data unavailable.", ticker)
                continue
            # Key frames by ticker; DataFrames are mutable and cannot be set members.
            raw_dataframes[ticker] = raw_frame
        if not len(raw_dataframes):
            raise RuntimeError("No data available for training.")

        # Keep the ticker map private and read-only; frame access always returns a copy.
        self._rawDF = MappingProxyType(raw_dataframes)
        logger.info("all raw_frames are loaded, Length of rawDF %d", len(self._rawDF))

    def get_frame(self, ticker: str) -> pd.DataFrame | None:
        """Return an isolated copy of a ticker frame without exposing cached data."""
        # Return None for tickers skipped during cache construction, matching dict.get.
        raw_frame = self._rawDF.get(ticker)
        if raw_frame is None:
            return None

        # A deep copy prevents edits to rows, columns, or values from reaching the cache.
        return raw_frame.copy(deep=True)


RawDfCache = _rawDataFrameCacheClass()
