# GRU sequence builder

[`gru_sequence_builder.py`](gru_sequence_builder.py) shares sequence rules
between the [GRU trainer](main.py) and the
[prediction engine](../../prediction_engine.py). The default sequence contains
30 candles.

## Training windows

`valid_window_starts()` returns rolling windows whose rows all have the same
calendar date. [`SlidingWindowDataset`](gru_sliding_window_dataset.py) keeps only
windows whose last row has a valid target. Earlier rows can provide context
even when they do not have labels. A window never crosses a date boundary.

## Inference sequence

`latest_session_sequence()` selects the newest date in the feature frame and
returns its last `sequence_length` rows. It returns `None` when there are too
few valid rows. The prediction engine reports insufficient sequence data; it
does not silently fall back to LightGBM.

Features are computed over the full chronological history before choosing the
sequence. Older sessions can warm up higher-timeframe indicators such as the
1h EMA 50, but are not included as GRU sequence steps.

## Boundaries

“Session” means calendar date from the candle timestamp. The builder does not
check exchange hours, missing minutes, or exact one-minute spacing. Triple
Barrier labels separately use the 15:15 market-close cutoff: a candle stamped
15:14 is eligible and one stamped 15:15 is excluded.
