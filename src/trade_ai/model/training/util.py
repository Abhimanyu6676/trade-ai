"""Shared data loading, preparation, partitioning, and download helpers."""

import asyncio
import json
import os
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import pandas as pd

from trade_ai.logger import logger
from trade_ai.model.stock_metadata import STOCK_METADATA
from trade_ai.openalgo.openalgo_client import openalgo
from trade_ai.openalgo.openalgoTypes import TYPE_OPENALGO_EXCHANGE
from trade_ai.util import merge_ohlcv_history

TICK_DATA_DIR = os.path.join(os.path.dirname(__file__), "tickData")


def atomic_write_json(path: str | Path, data: dict[str, object]) -> None:
    """Write a JSON sidecar to a temporary file and atomically replace it."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=output_path.parent, delete=False
        ) as output_file:
            temporary_path = output_file.name
            json.dump(data, output_file, indent=2)
            output_file.write("\n")
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def download_stock_history_in_chunks(
    ticker: str,
    exchange: TYPE_OPENALGO_EXCHANGE = "NSE",
    start_date: date = date(2020, 1, 1),
    end_date: date = date(2026, 7, 31),
    chunk_days: int = 30,
    retries: int = 3,
) -> pd.DataFrame | None:
    """Download historical 1-minute candles in inclusive date chunks."""
    if chunk_days < 1:
        raise ValueError("chunk_days must be at least 1")
    if retries < 1:
        raise ValueError("retries must be at least 1")

    current_start = start_date
    all_chunks: list[pd.DataFrame] = []

    logger.info(
        "[%s] Downloading historical data from %s to %s via OpenAlgo...",
        ticker,
        start_date.isoformat(),
        end_date.isoformat(),
    )

    while current_start <= end_date:
        # Treat both endpoints as inclusive, then resume on the following day.
        current_end = min(
            current_start + timedelta(days=chunk_days) - timedelta(days=1),
            end_date,
        )
        success = False

        for attempt in range(retries):
            try:
                df_chunk = asyncio.run(
                    openalgo.get_history(
                        symbol=ticker,
                        exchange=exchange,
                        interval="1m",
                        start_date=current_start,
                        end_date=current_end,
                    )
                )
                no_data = False
                if not isinstance(df_chunk, pd.DataFrame):
                    error_message = (
                        df_chunk.get("message", "non-DataFrame response")
                        if isinstance(df_chunk, dict)
                        else f"unexpected response type {type(df_chunk).__name__}"
                    )
                    if (
                        isinstance(df_chunk, dict)
                        and "no data available" in str(error_message).casefold()
                    ):
                        no_data = True
                    else:
                        raise RuntimeError(
                            f"OpenAlgo history request failed: {error_message}"
                        )
                elif df_chunk.empty:
                    no_data = True

                if no_data:
                    if all_chunks:
                        logger.error(
                            "[%s] Missing data for %s to %s after history began; "
                            "rejecting the incomplete download.",
                            ticker,
                            current_start,
                            current_end,
                        )
                        return None
                    logger.info(
                        "[%s] No history in initial range %s to %s; checking "
                        "the next chunk.",
                        ticker,
                        current_start,
                        current_end,
                    )
                    success = True
                    break

                all_chunks.append(df_chunk)
                logger.info(
                    "[%s] Received %d candles for range %s to %s.",
                    ticker,
                    len(df_chunk),
                    current_start,
                    current_end,
                )
                success = True
                break
            except Exception as exc:
                logger.warning(
                    "[%s] Retry %d failed for range %s to %s: %s",
                    ticker,
                    attempt + 1,
                    current_start,
                    current_end,
                    exc,
                )
                if attempt + 1 < retries:
                    sleep(2)

        if not success:
            logger.error(
                "[%s] Failed chunk %s to %s after %d attempts; aborting download.",
                ticker,
                current_start,
                current_end,
                retries,
            )
            return None

        current_start = current_end + timedelta(days=1)

    if not all_chunks:
        logger.warning(
            "[%s] No history was available in any requested chunk; skipping ticker.",
            ticker,
        )
        return None

    return merge_ohlcv_history(pd.concat(all_chunks))


def download_missing_stock_data() -> list[str]:
    """Download and save each configured ticker whose CSV cache is missing.

    Returns the tickers that could not be downloaded or saved. Existing cache
    files are left untouched; trainers read ticker data from CSV only.
    """
    cache_directory = Path(TICK_DATA_DIR)
    cache_directory.mkdir(parents=True, exist_ok=True)
    failed_tickers: list[str] = []
    missing_tickers = [
        ticker
        for ticker in STOCK_METADATA
        if not (cache_directory / f"{ticker}_history.csv").is_file()
    ]

    if not missing_tickers:
        logger.info("All configured ticker history CSVs are already present.")
        return failed_tickers

    logger.info(
        "Downloading missing history for %d configured tickers before training.",
        len(missing_tickers),
    )
    openalgo.initiate()
    for ticker in missing_tickers:
        cache_path = cache_directory / f"{ticker}_history.csv"
        try:
            frame = download_stock_history_in_chunks(ticker)
            if frame is None or frame.empty:
                failed_tickers.append(ticker)
                logger.warning(
                    "[%s] No history downloaded; ticker will be skipped.", ticker
                )
                continue
            frame.to_csv(cache_path, index=False)
            logger.info(
                "[%s] Saved %d downloaded candles to %s.",
                ticker,
                len(frame),
                cache_path,
            )
        except Exception:
            failed_tickers.append(ticker)
            logger.exception("[%s] Could not download or save ticker history.", ticker)

    if failed_tickers:
        logger.warning(
            "History download failed for %d tickers: %s",
            len(failed_tickers),
            ", ".join(failed_tickers),
        )
    else:
        logger.info("Finished downloading all missing ticker history.")
    return failed_tickers
