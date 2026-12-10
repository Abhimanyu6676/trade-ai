from collections.abc import Mapping
from pathlib import Path
from threading import Lock
from types import MappingProxyType

import pandas as pd

from trade_ai.logger import logger
from trade_ai.model.stock_metadata import STOCK_METADATA
from trade_ai.util import merge_ohlcv_history


TICK_DATA_DIR = Path(__file__).parent.parent / "tickData"


def load_stock_data(ticker: str) -> pd.DataFrame | None:
    """Load and normalize one ticker's history from its local CSV cache."""
    # Resolve the ticker's source file within the training data directory.
    stock_csv = TICK_DATA_DIR / f"{ticker}_history.csv"

    # Missing local history remains a skippable ticker, as in the old loader.
    if not stock_csv.exists():
        logger.warning(
            "[%s] Local dataset missing at %s; skipping ticker.", ticker, stock_csv
        )
        return None

    # Normalize the CSV through the shared OHLCV merger before caching its frame.
    logger.info("[%s] Loading local dataset from disk: %s", ticker, stock_csv)
    return merge_ohlcv_history(pd.read_csv(stock_csv))


class _rawDataFrameCacheClass:
    """Lazily cache source frames and provide consumers with isolated copies.

    Consumers receive deep copies, so edits cannot alter the cached source frame
    used by other training stages.
    NOTE: But ensure that no one is accessing and altering/modifying the original copy
    """

    _rawDF: Mapping[str, pd.DataFrame | None]

    def __init__(self):
        logger.info("This is RawDfCacheClass")
        # Keep an internal map for cache writes and expose only its read-only proxy.
        self._rawDFStorage: dict[str, pd.DataFrame | None] = {}
        self._rawDF = MappingProxyType(self._rawDFStorage)
        # Serialize first reads so concurrent callers cannot load one ticker twice.
        self._cache_lock = Lock()

    def get_frame(self, ticker: str) -> pd.DataFrame | None:
        """Load a ticker on first request and return an isolated frame copy."""
        # Unknown tickers were absent from the original preloaded cache as well.
        if ticker not in STOCK_METADATA:
            return None

        # Load each configured ticker once and remember missing or empty histories.
        with self._cache_lock:
            if ticker not in self._rawDF:
                logger.info("Loading raw_frame from CSV for %s...", ticker)
                raw_frame = load_stock_data(ticker)
                if raw_frame is None or raw_frame.empty:
                    logger.warning("Skipping %s: data unavailable.", ticker)
                    self._rawDFStorage[ticker] = None
                else:
                    # Keep DataFrames keyed by ticker; frames are mutable values.
                    self._rawDFStorage[ticker] = raw_frame

                # Keep the original completion summary after every ticker is checked.
                if len(self._rawDF) == len(STOCK_METADATA):
                    loaded_count = sum(
                        cached_frame is not None
                        for cached_frame in self._rawDF.values()
                    )
                    logger.info(
                        "all raw_frames are loaded, Length of rawDF %d", loaded_count
                    )

            raw_frame = self._rawDF[ticker]

        # A cached miss stays None; callers can skip this unavailable ticker.
        if raw_frame is None:
            return None

        # A deep copy prevents edits to rows, columns, or values from reaching the cache.
        return raw_frame.copy(deep=True)


RawDfCache = _rawDataFrameCacheClass()
