# trade-ai

`trade-ai` builds intraday forecasts from one-minute candles and serves decision
signals through a FastAPI service. It does not place or manage broker orders.

## Requirements

- Python 3.14 or newer and [`uv`](https://docs.astral.sh/uv/).
- An OpenAlgo endpoint and API key for market history.
- On Debian or Ubuntu, `libgomp1` for LightGBM.

## Setup and start

Run commands from the repository root. Create a local `.env` file with the
application settings below. Shell environment values take precedence over
values from `.env`.
The app loads this file automatically and requires all three settings to be
nonblank.

```dotenv
# OpenAlgo connection used to load market history.
OPENALGO_API_KEY=your-api-key
OPENALGO_HOST=https://your-openalgo-host

# Allowed browser origins for the sibling trade-ai-chat application.
TRADE_AI_CHAT_ORIGINS=http://localhost:3011,http://127.0.0.1:3011
```

Install dependencies from [`pyproject.toml`](pyproject.toml) and
[`uv.lock`](uv.lock), then start the API:

```sh
# Create or update the project environment from pyproject.toml and uv.lock.
uv sync

# Start the FastAPI application on port 3010.
uv run python src/trade_ai/app.py
```

Train compatible model artifacts before requesting predictions. The default
meta-ensemble needs the four specialist models and PPO policy. Follow the
[training guide](src/trade_ai/model/training/training.md) before the first
prediction; the server can start without artifacts, but prediction requests
return HTTP 503 until compatible artifacts are available.

For code reloads during development, run:

```sh
# Reload changed application modules while the server is running.
uv run jurigged --watch src/ -v src/trade_ai/app.py
```

If `nodemon` is installed globally, running `nodemon` from the repository root
uses the settings in [`nodemon.json`](nodemon.json).

If LightGBM reports that `libgomp.so.1` is missing on Debian or Ubuntu, install
the OpenMP runtime with `sudo apt-get install -y libgomp1`. If the host mounts
its temporary directory with `noexec`, use a repository-local cache:

```sh
# Keep temporary files and package cache in an executable repository directory.
mkdir -p .run_cache
export TMPDIR="$PWD/.run_cache"
export PIP_CACHE_DIR="$PWD/.run_cache"

# Retry the application after setting repository-local temporary paths.
uv run python src/trade_ai/app.py
```

- clean all __pycache__ folder from root recurrently
```bash
find . -type d -name "__pycache__" -exec rm -rf {} +
```
## Project structure

```text
trade-ai/
├── AGENTS.md                 # Repository workflow and maintenance rules
├── context.md                # Project flow and model-layer roles
├── readme.md                 # Setup, startup, and top-level structure
└── src/trade_ai/
    ├── config/               # Trading rules and artifact paths
    ├── indicator/            # Technical indicator implementations and notes
    ├── model/                # Feature inputs, training, and prediction
    ├── openalgo/              # OpenAlgo client and data contracts
    ├── server/                # FastAPI routes and endpoint guide
    └── strategy/              # Strategy notes
```

## Documentation

- [Project flow and model layers](context.md)
- [Training lifecycle](src/trade_ai/model/training/training.md)
- [Feature rules and model inputs](src/trade_ai/model/features.md)
- [Prediction engine](src/trade_ai/model/prediction_engine.md)
- [Server endpoints](src/trade_ai/server/server.md)
