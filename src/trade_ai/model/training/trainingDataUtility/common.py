from collections.abc import Iterable
from typing import Literal

import pandas as pd

from trade_ai.config.trading_config import MAX_HOLDING_PERIOD, Direction
from trade_ai.model.features import compute_normalized_features
from trade_ai.model.training.labeling import apply_triple_barrier

from .rawDfCacheClass import RawDfCache

ModelType = Literal["gru", "lgb"]


def build_market_metadata(
    frame: pd.DataFrame,
    ticker: str,
    row_indices: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Select PPO price and market-context rows aligned to predictions."""
    # GRU supplies sequence endpoint positions; LightGBM passes its selected
    # rows directly. Both routes produce one metadata row per prediction.
    selected = frame if row_indices is None else frame.iloc[list(row_indices)]

    # Keep close for simulated returns and ATR/volatility for PPO observations;
    # timestamp and ticker let the OOS loader align the four specialist streams.
    metadata = selected[
        ["timestamp", "close", "ATR_14_1m", "Vol_Ratio_10_30_1m"]
    ].copy()
    metadata.insert(0, "ticker", ticker)
    return metadata.reset_index(drop=True)


def prepare_directional_training_frame(
    ticker: str,
    direction: Direction,
    model_type: ModelType,
) -> pd.DataFrame | None:
    """Load one ticker and return its feature rows with directional targets."""
    # Load only the local candle cache; training workers own any download step.
    raw_frame = RawDfCache.get_frame(ticker)
    if raw_frame is None or raw_frame.empty:
        return None

    # Build the requested model's input columns while retaining source columns
    # such as close for label calculations and PPO simulation metadata.
    feature_frame = compute_normalized_features(
        raw_frame,
        ticker,
        model_type=model_type,
    ).reset_index(drop=True)

    # Attach direction-specific outcomes to entry rows. Callers keep this target
    # separate from the model input columns when they form training examples.
    feature_frame["target"] = apply_triple_barrier(
        feature_frame,
        direction=direction,
        max_holding_period=MAX_HOLDING_PERIOD,
    )
    return feature_frame
