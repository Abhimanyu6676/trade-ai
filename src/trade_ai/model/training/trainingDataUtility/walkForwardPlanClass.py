from collections.abc import Iterable
from datetime import date

import numpy as np
import pandas as pd

from trade_ai.config.trading_config import (
    ENTRY_END_HOUR,
    ENTRY_END_MINUTE,
    ENTRY_START_HOUR,
    ENTRY_START_MINUTE,
)
from trade_ai.logger import logger
from trade_ai.model.stock_metadata import STOCK_METADATA

from ..training_config import (
    SELECTION_END_FRACTION,
    SELECTION_FIT_FRACTION,
    WALK_FORWARD_FOLD_COUNT,
    WALK_FORWARD_OOS_END_FRACTION,
)
from ..training_types import WalkForwardPlan_t
from .rawDfCacheClass import RawDfCache

# DES-1 `_eligible_session_dates`


def _eligible_session_dates(frame: pd.DataFrame) -> set[pd.Timestamp]:
    """
    Return source-candle dates with at least one eligible label entry time.
    `eligible_session_dates(raw_frame)` turns candle timestamps into a set of dates that had at least one eligible entry-time candle. Here, the configured window is **10:00 through 14:30, inclusive**.

    For example, say ticker A has these timestamps:

    | Candle timestamp | In entry window? | Date returned? |
    |---|---:|---|
    | Jan 5, 09:59 | No | No |
    | Jan 5, 10:00 | Yes | Jan 5 |
    | Jan 5, 14:30 | Yes | Jan 5 |
    | Jan 5, 14:31 | No | No |
    | Jan 6, 11:00 | Yes | Jan 6 |

    Here’s how the function gets those dates:

    1. It checks that `frame` has a `timestamp` column. If not, it raises an error.
    2. `pd.to_datetime(..., errors="coerce")` converts the column to datetimes. Invalid values become `NaT`; `.dropna()` removes them.
    3. It converts each valid timestamp’s time of day into seconds since midnight. For example, 10:00 becomes `36,000`.
    4. It converts the configured start and end times to seconds in the same way.
    5. The filter keeps timestamps whose time is at or after the start and at or before the end.
    6. `.dt.normalize()` sets the time on each kept timestamp to midnight, leaving just its date.
    7. `set(...)` stores each date once, even if many eligible candles occurred on that date.

    Then `all_session_dates.update(...)` merges that ticker’s date set into the overall set. If ticker B also has eligible candles on Jan 5, adding Jan 5 again leaves only one Jan 5 in the combined set.
    """
    if "timestamp" not in frame.columns:
        raise ValueError("candle frame is missing its timestamp column")
    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce").dropna()
    seconds = (
        timestamps.dt.hour * 3600 + timestamps.dt.minute * 60 + timestamps.dt.second
    )
    start_seconds = ENTRY_START_HOUR * 3600 + ENTRY_START_MINUTE * 60
    end_seconds = ENTRY_END_HOUR * 3600 + ENTRY_END_MINUTE * 60
    return set(
        timestamps.loc[
            (seconds >= start_seconds) & (seconds <= end_seconds)
        ].dt.normalize()
    )


# DES-1 `_global_walk_forward_plan`


def _global_walk_forward_plan(
    session_dates: Iterable[date | pd.Timestamp],
    fold_count: int = WALK_FORWARD_FOLD_COUNT,
) -> WalkForwardPlan_t:
    """Plan shared chronological periods over pooled ticker session dates.

    The first 55% fits an initial base model, the next 15% selects its epoch or
    boosting rounds, the next 20% is divided into expanding OOS folds, and the
    newest 10% is reserved for final evaluation.
    """
    if fold_count < 2:
        raise ValueError("at least two walk-forward OOS folds are required")
    unique_dates = pd.DatetimeIndex(
        sorted({pd.Timestamp(value).normalize() for value in session_dates})
    )
    if not len(unique_dates):
        raise RuntimeError(
            "No unique session dates are available for the walk-forward plan"
        )

    validation_index = int(len(unique_dates) * SELECTION_FIT_FRACTION)
    oos_index = int(len(unique_dates) * SELECTION_END_FRACTION)
    final_index = int(len(unique_dates) * WALK_FORWARD_OOS_END_FRACTION)
    if (
        validation_index < 1
        or oos_index <= validation_index
        or final_index - oos_index < fold_count
        or final_index >= len(unique_dates)
    ):
        raise RuntimeError(
            "Not enough unique session dates for initial fit, validation, "
            f"{fold_count} OOS folds, and a final holdout"
        )
    fold_indices = np.linspace(oos_index, final_index, fold_count + 1).astype(int)
    if len(set(fold_indices.tolist())) != fold_count + 1:
        raise RuntimeError(
            "Not enough unique session dates to form non-empty OOS folds"
        )
    fold_boundaries = tuple(unique_dates[index] for index in fold_indices)
    folds = tuple(zip(fold_boundaries[:-1], fold_boundaries[1:], strict=True))
    return WalkForwardPlan_t(
        validation_start=unique_dates[validation_index],
        oos_start=unique_dates[oos_index],
        final_holdout_start=unique_dates[final_index],
        oos_folds=folds,
    )


class _createWalkForwardPlanCacheClass:
    """
    One shared date plan covers all tickers; ticker rows are never randomized into different time periods.
    The trainer first builds one shared chronological split from dates across all tickers. That keeps each date on the same side of the split for every ticker.
    The shared split uses the **union of dates**: Jan 1–13. Both tickers follow the same cutoff, even though their histories differ.

    For example, with a cutoff after Jan 7:

    | Ticker | Training dates | Validation dates |
    |---|---|---|
    | A (Jan 1–10) | Jan 1–7 | Jan 8–10 |
    | B (Jan 3–13) | Jan 3–7 | Jan 8–13 |

    So Jan 8 stays in validation for both tickers. Ticker B’s Jan 1–2 and ticker A’s Jan 11–13 simply do not exist in their data.
    """

    plan: WalkForwardPlan_t

    def __init__(self):
        logger.info("EligibleSessionCacheClass Construnctor")
        all_session_dates: set[pd.Timestamp] = set()
        tickers = list(STOCK_METADATA.keys())

        for ticker in tickers:
            logger.info(
                "Collecting eligible session dates for %s from RawDfCache", ticker
            )
            raw_frame = RawDfCache.get_frame(ticker)
            if raw_frame is None or raw_frame.empty:
                logger.warning("Skipping %s: data unavailable.", ticker)
                continue
            # Key frames by ticker; DataFrames are mutable and cannot be set members.
            logger.info("raw_frame was available for %s from RawDfCache", ticker)
            all_session_dates.update(_eligible_session_dates(raw_frame))
        if not all_session_dates:
            raise RuntimeError("No eligible GRU training session dates were prepared.")

        logger.info(
            "Eligible session dates: count=%d, first=%s, last=%s",
            len(all_session_dates),
            min(all_session_dates).strftime("%Y-%m-%d"),
            max(all_session_dates).strftime("%Y-%m-%d"),
        )
        self.plan = _global_walk_forward_plan(all_session_dates)


WalkForwardPlanCache = _createWalkForwardPlanCacheClass()
