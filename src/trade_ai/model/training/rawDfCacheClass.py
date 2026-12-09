import pandas as pd

from trade_ai.logger import logger
from trade_ai.model.stock_metadata import STOCK_METADATA

from .util import load_stock_data


class _rawDataFrameCacheClass:
    rawDF: dict[str, pd.DataFrame]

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

        self.rawDF = raw_dataframes
        logger.info("all raw_frames are loaded, Length of rawDF %d", len(self.rawDF))


RawDfCache = _rawDataFrameCacheClass()
