from dataclasses import dataclass

import pandas as pd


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
