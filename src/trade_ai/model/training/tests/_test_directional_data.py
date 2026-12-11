import pandas as pd

from trade_ai.model.stock_metadata import STOCK_METADATA
from trade_ai.model.training.trainingDataUtility.common import (
    prepare_directional_training_frame,
)
from trade_ai.model.training.trainingDataUtility.rawDfCacheClass import RawDfCache
from trade_ai.model.training.trainingDataUtility.walkForwardPlanClass import (
    _eligible_session_dates,
)

from ..train_gru.dataBuilder.gru_sequence_builder import session_dates

raw_dates, cache_dates = set(), set()
for t in list(STOCK_METADATA.keys())[:5]:  # check first 5 tickers
    raw = RawDfCache.get_frame(t)
    if raw is not None and not raw.empty:
        raw_dates.update(_eligible_session_dates(raw))
    prep = prepare_directional_training_frame(t, "long", model_type="gru")
    if prep is not None:
        cache_dates.update(pd.to_datetime(session_dates(prep["timestamp"].dropna())))

print("Exact match:", raw_dates == cache_dates)
print("Only in raw:", sorted(raw_dates - cache_dates)[:5])
print("Only in cache:", sorted(cache_dates - raw_dates)[:5])
