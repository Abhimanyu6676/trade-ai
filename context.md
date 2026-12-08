# Project context

`trade-ai` turns one-minute market history into intraday decision signals. The
application serves its predictions through FastAPI and does not send broker
orders. See [readme.md](readme.md) for setup and startup.

## Application flow

1. [app.py](src/trade_ai/app.py) loads the model manager and starts the API.
2. A prediction request loads candle history, builds the required features, and
   runs the selected model layers.
3. The API returns the model probabilities and decision fields in its response.

## Model layers

The default prediction stacks four specialists beneath one policy:

1. Long and short LightGBM models evaluate the latest feature row.
2. Long and short GRU models evaluate same-session candle sequences.
3. The PPO meta-agent combines all four outputs with portfolio state and
   selects flat, long, or short exposure.

Compatible artifacts must be trained before the first usable prediction. The
server may start without them, but requests return HTTP 503 until the required
models are available. The complete lifecycle lives in the
[training guide](src/trade_ai/model/training/training.md).

Raw OHLCV candles support feature calculations and simulation; they are not
model inputs. See [features.md](src/trade_ai/model/features.md) for the input
rules and [prediction_engine.md](src/trade_ai/model/prediction_engine.md) for
inference behavior.

Training-stage implementation notes: [LightGBM](src/trade_ai/model/training/train_lgb/index.md),
[GRU](src/trade_ai/model/training/train_gru/main.md), and
[PPO](src/trade_ai/model/training/train_rl/index.md). The complete lifecycle
and stage order remain in the [training guide](src/trade_ai/model/training/training.md).

See the [server guide](src/trade_ai/server/server.md) for endpoint contracts.
