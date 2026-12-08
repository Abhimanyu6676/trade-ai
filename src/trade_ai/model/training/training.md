# Model Training Lifecycle

The training package has two directional specialist pipelines and one shared
PPO meta-agent. Long and short use the same multi-timeframe feature definitions
but separate label semantics and checkpoint directories. The meta-agent sees
frozen, chronological out-of-sample predictions from all four specialists.
Training only creates forecast and policy artifacts; it does not send broker
orders.

## Configuration and labels

`trade_ai/config/trading_config.py` is the source of truth for the strategy
schema, baseline barriers, supported bracket multipliers, holding period,
market times, model directories, and RL simulation costs. The current rules
are:

- Long take profit is +1.0% and stop loss is -0.5% from entry.
- Short take profit is -1.0% and stop loss is +0.5% from entry.
- Labels use `1` for take profit first, `-1` for stop loss first, and `0` for
  timeout for both directions. The classes describe the outcome of the
  direction-specific trade.
- Entries are allowed from 10:00 through 14:30. Future close checks stop at the
  earlier of 60 bars, the calendar-date boundary, or the 15:15 market close.
  The candle timestamp is at candle open, so the 15:14 candle is eligible and
  15:15 is excluded.

The base labelers always use the baseline barriers above. PPO selects a bracket
multiplier of 0.75, 1.0, or 1.25 at entry and scales both distances by that same
value, preserving the 2:1 target-to-stop ratio. Raw OHLCV stays in the
calculation frame and is excluded from all four base-model inputs.

Increment `SCHEMA_VERSION` whenever features, labels, direction semantics, RL
observation fields, or action meanings change. Loaders reject artifacts with an
older version and request retraining. Feature and label schema versions are
also kept in each manifest for specific compatibility errors. The PPO action
and observation contract is schema version 3. Because the shared trading schema
is recorded in the base-model manifests too, existing version-2 base models and
PPO artifacts must all be retrained before prediction resumes.

## Training selectors

`train_master_helper.py` supports these model and download flags:
`--long_lgb`, `--long_gru`, `--short_lgb`, `--short_gru`, `--meta_ensemble`,
`--download`, and `--all`. In an interactive terminal, the CLI opens a
multi-option selector after the execution mode is chosen; any model flags
supplied on the command line are preselected for confirmation and can be changed
before training starts. In a non-interactive terminal, explicit flags run
directly because a selector cannot be shown. `--all` downloads missing ticker
history, trains all four specialists, then trains PPO.
Use `--download` with model flags to request the download step alongside selected
training stages. The public `train_master.py` entry point first asks whether to
use single-thread or multi-thread execution, then forwards the training flags to
that runner. In a non-interactive terminal, use `--single-thread` or
`--multi-thread`; with neither flag, multi-thread execution remains the default.
The command stores long and short specialist selections in separate typed tuples.
Canceling either selector or confirming an empty training selection exits without
starting a stage.

Examples:

```sh
# Request all supported model options
uv run python -m trade_ai.model.training.train_master --all

# Request only short-side GRU
uv run python -m trade_ai.model.training.train_master --short_gru

# Request only the shared policy
uv run python -m trade_ai.model.training.train_master --meta_ensemble
```

## GRU trainer variants

The long and short wrappers, and the training coordinator, use the active GRU
trainer in `train_gru/index.py`. It caches prepared ticker features across
date partitions, globally shuffles fit sequences across tickers, uses a minimum
batch size of 2,048, and takes every fourth eligible endpoint in fit
partitions. Validation, OOS, and final-holdout sequences retain every endpoint.
On CPU, it uses two persistent data-loader workers, caps PyTorch intra-op
threads at half the available logical CPUs, and enables bfloat16 autocast only
when CPU support is detected. These fit-sampling and batching changes can
change optimization and accuracy. The trainer writes the standard GRU
checkpoints and OOS streams consumed by inference and PPO.

`train_gru_legacy.py` preserves the prior per-ticker, stride-1, float32 training
path with a default batch size of 256. It writes to the same standard artifact
paths as the active GRU trainer, so running either trainer replaces that
direction's checkpoint and prediction streams.

`train_gru_mild_optmized.py` caches prepared features and uses vectorized window
fetching while keeping stride 1 and float32 execution. Its default batch size
is 2,048, and its outputs stay under
`model/.run_cache/experiments/train_gru_mild_optmized/` for comparison.

Each module can be run directly for one direction:

```sh
uv run python -m trade_ai.model.training.train_gru.index --direction long
uv run python -m trade_ai.model.training.train_gru_legacy --direction long
uv run python -m trade_ai.model.training.train_gru_mild_optmized --direction long
```

## Training execution

`train_master_multiThread.py` is the parallel parent coordinator. The short
`train_master.py` entry point selects the single-thread or multi-thread runner
and passes through the training options. The multi-thread runner starts selected
stages in separate detached tmux sessions, each with its own log and exit-status file under
`.run_cache/training-logs/<run-id>/`. A worker command dispatches to the existing
download, direction-group, or PPO stage function. Logs are also piped through
`tee` into the tmux pane, so they remain available after the worker exits.

The coordinator waits for the optional download session before training starts.
Partial ticker-download failures retain the existing behavior: training proceeds
with available data, while a download-only request returns failure if any ticker
download fails. Selected long and short direction sessions then start together;
within each session, LightGBM runs before GRU, and peer model failures do not
skip other selected specialists. After both directions finish, PPO starts only
when selected base stages succeeded. A PPO-only request starts its session
without base-training sessions. The coordinator returns failure if any required
training stage fails.

Each run prints its tmux session name, attach command, graceful stop command,
and log path. From a regular shell, attach with `tmux attach -t <session>`; from
another tmux session, switch with `tmux switch-client -t <session>`. Detach with
`Ctrl+B`, then `D`. Stop a worker with `tmux send-keys -t <session> C-c`; the
coordinator records the nonzero worker status and continues collecting results
from its peers. Run the coordinator inside its own tmux session if it must keep
waiting after your SSH connection closes. The tmux executable is required on the
training host for multi-thread execution; single-thread execution does not
require it. The runner does not set CPU affinity or library thread limits. The
active GRU trainer applies its own PyTorch CPU thread limit; LightGBM and other
libraries use their configured defaults.

The CLI does not initialize the inference model manager, back up or unload
loaded models, or reload artifacts afterward. Trainer modules manage their own
artifact writes and validation. Run it independently on the training VPS;
deploy resulting artifacts to the inference VPS and restart or reload that
service separately.
For sequential execution without per-stage tmux sessions, select the
single-thread runner through `train_master.py`. It runs download, the long
direction, the short direction, and PPO in order in the CLI process.
“Sequential” describes stage scheduling; LightGBM and PyTorch may still use
their configured internal CPU threads.
Each base model must have exactly one registered trainer; duplicate registrations
and missing model handlers fail during CLI initialization. Stage failures are
logged and returned as unsuccessful results; stages that return normally log
their elapsed time and result.

Both trainers use the ticker universe in `model/stock_metadata.py`, load local
OHLCV CSVs through `training/util.py`, build direction-specific labels, and
attempt every ticker configured in `STOCK_METADATA`. Tickers with missing or
insufficient data are skipped and logged. One pooled calendar gives
every ticker the same whole-session boundaries: 55% initial fitting, the next
15% model selection, the next 20% in four expanding OOS forecast folds, and the
newest 10% as a final holdout. Up to 60 candle rows are purged before fit
boundaries so label look-ahead does not cross into the next period.

Both base-model collectors use shared helpers in `training/util.py`.
`prepare_directional_training_frame()` loads one ticker, builds the requested
model's features, and attaches direction-specific Triple Barrier targets.
`date_partition_row_bounds()` applies the shared date splits and fit purge;
`build_market_metadata()` selects the price and 1-minute context used by PPO.
The collectors keep model-specific sample construction: LightGBM uses
individual rows, while GRU builds same-session sequences and attaches each
target to its sequence endpoint.

The shared `train_lgb.py` workflow is owned by `LGB_TrainingClass`; the long
and short entry points bind their direction and call its `train()` method.
Its `_select_training_iterations()` helper runs the validation selector and
returns the chosen iteration count plus the scalar metrics needed by refits and
the schema sidecar. The training loop runs each OOS fold through
`_train_walk_forward_fold()`, which returns only fold metadata and probabilities.
LightGBM uses its native categorical `Cap` and `Sector` fields, selects the
boosting-round count on the middle validation period, and proceeds only if its
validation logloss beats the training class-prior baseline. GRU uses
same-calendar-date 30-candle windows, keeps unlabeled rows as context, and
selects its epoch by validation loss. With those settings fixed, each fold gets
a fresh model fitted on all eligible prior dates (with the boundary purge) and
predicts only its next chronological block. After fold generation, each family
refits on all eligible history before the newest 10%, using the selected round
or epoch count, and saves that model for inference. A LightGBM run that fails
its validation baseline gate does not replace its existing checkpoint or write
new prediction streams.

The fold predictions include ticker, timestamp, close, ATR, volatility ratio,
fold ID, and the exclusive model-training cutoff. The four OOS manifests record
schemas and final-checkpoint SHA-256 digests; PPO rejects missing, stale, or
misaligned streams. Final-holdout predictions are saved separately. Splits are
not randomized across rows or tickers: missing tickers are skipped, while all
eligible tickers use the same global session dates. The active GRU trainer
shuffles fit sequences globally across tickers and samples fit endpoints at
stride 4; validation and prediction partitions use stride 1. LightGBM uses its
configured bagging/feature sampling, and PPO samples episodes within its fit
partition; none of these choices move rows across date boundaries.

## Unified PPO meta-agent

The Gymnasium environment observes all four three-class probability vectors,
long and short model agreement, scaled relative 1m ATR and volatility ratio,
portfolio position, unrealized return, bars held, and the active bracket
multiplier. ATR is volatility context for the policy; it does not set the
profit or stop distance. Its 19 discrete actions are flat or long/short at
0.5x/1x/1.5x size, crossed with bracket widths 0.75x/1.0x/1.25x. The flat
action is shared. At entry, the selected width scales both baseline barriers:
long TP +1.0% / SL -0.5%, short TP -1.0% / SL +0.5%. The selected multiplier
stays fixed while the position remains open. The 20-value observation and
19-action contract are stored in the policy sidecar and validated when loading.

The PPO inputs have bounded or relative scales: probabilities and agreement are
0–1, ATR is relative to close then clipped/scaled, the volatility ratio is
clipped/scaled, position is divided by the maximum size, unrealized portfolio
return is clipped/scaled, holding bars are divided by the 60-bar limit, and the
active bracket multiplier is mapped to [-1, 1] while in a position. There are
no raw price, volume, timestamp, or ticker-id observations.

The historical simulator uses close-to-close returns and the baseline
direction-specific barriers scaled by the selected entry multiplier, a 60-bar
cap, an estimated 5 bp one-way transaction cost, an entry penalty when the
side's models disagree, and an incremental drawdown penalty. It ends episodes
at the ticker's calendar-session boundary.
It does not model intrabar ordering, spreads, market impact, partial fills, or
broker execution. The 5 bp cost and reward weights are modeling assumptions in
the centralized config, not measured OpenAlgo costs.

PPO training and policy selection use only aligned predictions from the four
walk-forward OOS folds. The earlier 80% of their session dates is PPO fit data;
the later 20% selects the deterministic candidate. PPO retains a candidate only
when its mean reward on this selection period beats the flat zero-reward
baseline. After that decision, the trainer evaluates every available
ticker/session episode from the newest 10% final holdout and records the result
in the policy schema. The holdout score does not decide whether to save the
candidate. It is a post-selection report for that run, not evidence of live
profitability; repeated runs and manual tuning after viewing it can contaminate
the holdout.

The training modules run these chronological splits, purges, validation gates,
OOS generation, provenance checks, and final reporting automatically. This
reduces leakage risk but cannot identify look-ahead already present in upstream
data or feature calculations, prevent survivorship bias, or make repeated human
selection on the final holdout safe.

## Artifacts and loading

`training/util.py:download_missing_stock_data()` downloads missing ticker CSVs
when invoked. It uses the chunked downloader in the same module, which requests
adjacent inclusive 30-calendar-day OpenAlgo chunks with up to three attempts.
The current default download window ends 2026-07-31; a configured ticker listed
after that date is skipped unless a newer local cache exists. Empty initial
chunks—including OpenAlgo's “no data available” response—are skipped until the
first data chunk. Any empty/no-data chunk after history begins rejects the full
download so a gapped CSV is not saved. If all chunks are empty, the ticker is
not cached. Failed downloads are not cached, and existing history caches are
not automatically refreshed. Model trainers load local CSVs only.

Artifacts are stored under `src/trade_ai/model/.run_cache/`:

- `long/lgb_model.txt` plus its schema sidecar.
- `long/gru_model.pth`.
- `short/lgb_model.txt` plus its schema sidecar.
- `short/gru_model.pth`.
- `rl/meta_agent.zip` plus `meta_agent.schema.json`.
- `rl/oos/` contains per-specialist `*_oos.csv` walk-forward predictions and
  `*_final.csv` final-holdout predictions, each with a schema sidecar.

The model manager validates trading, feature, label, direction, and ordered
input schemas for every base model. It loads PPO only when the observation and
action contracts match and the four checkpoint hashes equal the hashes recorded
in the policy manifest. After a base model changes, the existing PPO policy
will not load until PPO is retrained against those exact base files. The
training CLI does not back up the previous policy.

When `--meta_ensemble` is selected, PPO trains in its own tmux session after
selected base stages succeed. A PPO-only request uses current OOS predictions
from all four specialists.

## Launching training

For multi-thread execution, run the coordinator from the repository root inside
tmux if it must continue waiting after your SSH connection closes. It creates
separately attachable worker sessions for the selected stages:

```sh
tmux new -s trade-ai-training
uv run python -m trade_ai.model.training.train_master --multi-thread --all
```

For sequential stage execution, select the single-thread runner with the same
training flags:

```sh
# Run stages in order without launching per-stage tmux sessions.
uv run python -m trade_ai.model.training.train_master --single-thread --all
```

In an interactive terminal, the selector opens even when flags are supplied;
those choices start preselected for confirmation. In a non-interactive terminal,
explicit flags run directly. Detach from the coordinator with `Ctrl+B`, then
`D`; reconnect with `tmux attach -t trade-ai-training`. The coordinator prints
the individual worker session names for attaching to or stopping download,
direction, and PPO stages. Logs and status files are saved under
`.run_cache/training-logs/`.
