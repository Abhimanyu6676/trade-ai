import pandas as pd

from trade_ai.logger import logger
from trade_ai.model.stock_metadata import STOCK_METADATA
from trade_ai.model.training.util import eligible_session_dates, load_stock_data


class RawDfCacheClass:
    rawDF: dict[str, pd.DataFrame]

    def __init__(self):
        logger.highlight("This is RawDfCacheClass")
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
        logger.highlight(
            "all raw_frames are loaded, Length of rawDF %d", len(self.rawDF)
        )


RawDfCache = RawDfCacheClass()


class EligibleSessionCacheClass:
    allSessionDates: set[pd.Timestamp]

    def __init__(self):
        logger.highlight("This is EligibleSessionCacheClass")
        all_session_dates: set[pd.Timestamp] = set()
        tickers = list(STOCK_METADATA.keys())

        for ticker in tickers:
            logger.info(
                "Collecting eligible session dates for %s from RawDfCache", ticker
            )
            raw_frame = RawDfCache.rawDF[ticker]
            if raw_frame is None or raw_frame.empty:
                logger.warning("Skipping %s: data unavailable.", ticker)
                continue
            # Key frames by ticker; DataFrames are mutable and cannot be set members.
            logger.info("raw_frame was available for %s from RawDfCache", ticker)
            all_session_dates.update(eligible_session_dates(raw_frame))
        if not all_session_dates:
            raise RuntimeError("No eligible GRU training session dates were prepared.")

        self.allSessionDates = all_session_dates
        logger.highlight(
            "Eligible session dates: count=%d, first=%s, last=%s",
            len(self.allSessionDates),
            min(self.allSessionDates).strftime("%Y-%m-%d"),
            max(self.allSessionDates).strftime("%Y-%m-%d"),
        )


EligibleSessionCache = EligibleSessionCacheClass()
