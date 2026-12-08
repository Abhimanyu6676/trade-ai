# Prediction engine

[`prediction_engine.py`](prediction_engine.py) runs the selected model layers
and formats their forecasts. The API returns decisions and probabilities; it
does not place trades.

## Model loading

- [`models.py`](models.py) owns the active model instances and loads the four
  directional specialists and PPO policy at application startup.
- The GRU input width is read from `gru.weight_ih_l0` in the checkpoint, so
  startup does not need to read candle history or wait for a prediction.
- The default meta-ensemble requires all four base checkpoints and a
  schema-compatible PPO checkpoint. A specialist-only request runs only its
  selected compatible base model and does not invoke PPO.
- `GRUTradingBrain` is defined in [`models.py`](models.py): two GRU layers, a
  hidden size of 64, and a three-class output layer.
- The model manager exposes unload, backup, in-memory access, and checkpoint
  reload operations. The training coordinator
  ([`train_master/index.py`](training/train_master/index.py)) runs separately
  and does not manage serving models; deploy artifacts to the inference host.

## Inference flow

1. The route calls `predict_with_history()` and determines the target date from
   the latest supplied candle, or from today when candles are omitted.
2. The engine requests at least 30 prior trading sessions from the candle
   store. If the caller supplied no candles, it fetches the target day's data
   from OpenAlgo.
3. Target-day candles are merged with prior history for the request and are
   not added to the in-memory history store.
4. `predict_from_dataframe()` passes the merged frame to
   `_predict_normalized()`. The direct `predict()` helper normalizes its input
   and uses the same path.
5. The requested model family selects the feature pipeline. The meta-ensemble
   computes both LightGBM and GRU features; a specialist request computes only
   its own family. PPO uses relative ATR and volatility ratio as context.
6. For the meta-ensemble, LightGBM models use the latest valid feature row.
   GRU models use the last valid sequence from the newest calendar date.
7. The four specialist probability vectors, volatility context, and optional
   portfolio state become the PPO observation. PPO selects exposure, size, and
   bracket width. The API returns a fixed `PredictionBreakdown` with nested
   long and short specialist probabilities and root-level policy fields.

A specialist-only request returns that model's class and probability vector.
Other specialist and opposite-direction fields remain null, as do PPO signal,
position-size, and bracket fields.

## Limits and related details

- Training and inference share the 30-candle default in
  [`gru_sequence_builder.py`](training/train_gru/gru_sequence_builder.py).
- Session grouping uses calendar dates. It does not enforce exchange hours or
  exact one-minute spacing.
- The history store requires every expected exchange trading date and logs
  observed intraday gaps over one minute. It does not synthesize missing
  candles because an interval may have had no trades.
- If the newest session has too few valid same-date GRU rows, GRU and
  meta-ensemble requests return an insufficient-data error.
- Confidence is a specialist probability, not a calibrated guarantee.

See [features.md](features.md) for model inputs and
[server.md](../server/server.md) for endpoint contracts.
