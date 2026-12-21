from dataclasses import dataclass

import pandas as pd
from pydantic import BaseModel, ConfigDict


class LightGBMSelectionResult(BaseModel):
    """Keep validated selector metrics needed by later LightGBM stages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    selected_iterations: int
    train_multi_logloss: float | None
    validation_multi_logloss: float
    class_prior_validation_multi_logloss: float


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
