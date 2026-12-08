# PPO trading environment

[`trading_env.py`](trading_env.py) defines the observation and action contract
used by PPO training and inference. The end-to-end PPO training stages are in
the [training lifecycle guide](training.md), with trainer selection details in
[`train_rl/index.md`](train_rl/index.md).

## Observation

The environment builds a 20-value observation from:

- Four three-class probability vectors, one for each direction and model family.
- Long and short LightGBM/GRU agreement scores.
- Scaled relative ATR and volatility ratio.
- Current position, unrealized return, bars held, and active bracket width.

`OBSERVATION_FEATURES` defines the ordered names. Changes to this order or its
meaning require an artifact schema update and retraining.

## Actions and position state

The unified action space has 19 discrete actions: flat, or long/short exposure
at 0.5x, 1x, or 1.5x size, each with a 0.75x, 1x, or 1.25x bracket multiplier.
The multiplier scales the baseline target and stop together, preserving the
2:1 ratio, and remains fixed while the position is open. ATR informs
volatility context; it does not set the bracket.

## Episode and reward assumptions

Each episode represents one ticker and trading session from aligned base-model
forecasts. The simulator uses close-to-close returns, a 60-bar holding cap,
estimated one-way transaction costs, extra disagreement entry costs, and an
incremental drawdown penalty. It does not simulate intrabar barrier ordering,
order books, spread, market impact, partial fills, or broker execution.
