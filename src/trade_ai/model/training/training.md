# Training lifecycle

This guide owns the end-to-end training pipeline, chronological data splits,
commands, failure handling, and artifact handoff. Implementation details for
each stage live in the linked module notes. See the [training flow
diagram](trainingFlow.md) for the stage order and downstream artifact handoff.

## Trading and label contract

[`trading_config.py`](../../config/trading_config.py) defines trading rules,
label barriers, artifact paths, and simulator assumptions.

- Long labels use a +1.0% target and -0.5% stop; short labels mirror those at
  -1.0% and +0.5%.
- Classes are trade-relative: `1` means target first, `-1` means stop first,
  and `0` means timeout.
- Entries run 10:00–14:30. Look-ahead ends at 60 bars, the session boundary, or
  15:15. Candle times are at open, so 15:14 is eligible and 15:15 is excluded.
- PPO can scale both baseline barriers by 0.75, 1.0, or 1.25, preserving the
  2:1 target-to-stop ratio.

Increment `SCHEMA_VERSION` when features, labels, directional meaning, PPO
observations, or actions change. Feature and label versions are also recorded
in manifests. Feature definitions and scaling rules belong in
[features.md](../features.md).

## Run training

[`train_master/main.py`](train_master/main.py) parses runner mode and stage
choices, loads the environment, then dispatches work. Its stable component map
is in the [coordinator notes](train_master/main.md). Interactive sessions ask
for mode and stages. Non-interactive runs default to single-thread; use
`--single-thread` or `--multi-thread` to choose explicitly.

Supported stage flags are `--long_lgb`, `--long_gru`, `--short_lgb`,
`--short_gru`, `--meta_ensemble`, `--download`, and `--all`. An interactive
stage selector preselects command-line choices for confirmation. Empty or
cancelled selections exit without starting a stage.

```sh
# Download missing history, train all four specialists, then train PPO.
uv run python -m trade_ai.model.training.train_master.main --all

# Run those stages with tmux workers.
uv run python -m trade_ai.model.training.train_master.main --multi-thread --all

# Train one specialist or PPO using existing history and OOS artifacts.
uv run python -m trade_ai.model.training.train_master.main --short_gru
uv run python -m trade_ai.model.training.train_master.main --meta_ensemble

# To save logs in a file along with showing in terminal run following command
mkdir -p src/trade_ai/model/.run_cache/logs
set -o pipefail
uv run python -m trade_ai.model.training.train_master.main 2>&1 | tee src/trade_ai/model/.run_cache/logs/training.log
```

Use `--download` with model flags to fetch missing data before training. The
multi-thread runner requires `tmux`; the single-thread runner does not.
When new or refreshed history is imported, finish the download/import stage
before launching model training. The shared walk-forward plan cache is built
from local CSVs when a base trainer imports it, so data added afterward will
not be included in that plan. Keep the CSVs unchanged for the duration of each
training run. The direction trainers are imported inside their selected stage,
after the sequential runner finishes its requested download or the parallel
runner's download worker exits. Importing the runner itself does not initialize
the walk-forward plan cache.
For long runs over SSH, start the coordinator inside tmux so it can keep
collecting stage results after the connection closes:

```sh
# Start a named tmux session for the training coordinator.
tmux new -s trade-ai-training

# Run the coordinator in that session.
uv run python -m trade_ai.model.training.train_master.main --multi-thread --all
```

Detach with `Ctrl+B`, then `D`; reconnect with `tmux attach -t trade-ai-training`.

## Firestore training state

The sequential coordinator checks the active schema, feature, and label version
in Firestore before training. The active version is stored in
`ACTIVE_TRAINING_VERSION`; the session document is stored at the active
version ID, and model records are stored in that version's `models`
subcollection. When local versions change, the coordinator advances the active
version only after the previous session is `FINISHED`, then creates the new
session document.

The sequential runner checks a separate model record for each selected base
model. Missing records allow training; LightGBM creates and updates its record,
while GRU does not currently persist one. Records marked `IN_PROGRESS` require
the direct sequential runner's resume option, while `FINISHED` records are
skipped. The documented `train_master/main.py` entry point does not pass a
resume option. Session completion is still pending: the runner has a TODO to
mark the session `FINISHED` after PPO succeeds. See the
[Firestore notes](../../db/firestore.md) for the document layout and current
implementation boundary.

The LightGBM trainer saves successful selector output, merged fold predictions,
final-holdout predictions, and the final Booster in GCS, then records completed
stage data in its model document. Later calls reload saved fold or final-fit
outputs so prediction-stream writing can finish after a restart. Interrupted
folds and final fits are retried from their beginning. The documented
`train_master/main.py` entry point also does not parse or pass a resume option,
although the sequential-runner module has a direct `--resume` path. See the
[LightGBM notes](train_lgb/main.md) for the selector cache behavior.

## Data preparation and chronological splits

The ticker universe comes from [`stock_metadata.py`](../stock_metadata.py).
The shared downloader and partition helpers live in [`util.py`](util.py); model
stages do not download history themselves. Shared feature-frame preparation
and PPO prediction metadata assembly live in
[`trainingDataUtility/common.py`](trainingDataUtility/common.py). Raw CSV reads
go through [`RawDfCache`](trainingDataUtility/rawDfCacheClass.py), which loads a
ticker on its first request, retains the source frame, and returns a deep copy
to each consumer. Missing or empty tickers are remembered for the rest of that
process.
`--download` invokes the shared downloader, which
requests adjacent inclusive 30-calendar-day OpenAlgo chunks with up to three
attempts. Empty initial chunks are skipped until history begins; an empty chunk
after that rejects the download to avoid saving a gap. Failed downloads are not
cached. The current download window ends 2026-07-31; tickers listed later are
skipped unless a newer local CSV exists.

Every ticker uses the same pooled chronological session boundaries:

1. The oldest 55% fits the initial model.
2. The next 15% selects LightGBM rounds or the GRU epoch.
3. The next 20% supplies four expanding walk-forward OOS folds.
4. The newest 10% is a final holdout, reported after selection and never used
   to choose a candidate.

Up to 60 candle rows are purged before fit boundaries so label look-ahead does
not cross between partitions. Missing or insufficient ticker histories are
logged and skipped. Date partitions are chronological across tickers, not
randomized.

[`WalkForwardPlanCache`](trainingDataUtility/walkForwardPlanClass.py) supplies
the same pooled eligible-date plan to LightGBM and GRU, for both directions.
Plan construction requests every configured ticker, so each available CSV is
loaded once into that process's raw-frame cache before later feature preparation
requests copies from memory. The single-thread coordinator completes an
optional download before importing a direction trainer. The first selected
trainer import in each process constructs the shared plan from the available
CSV files before preparing its model-specific ticker cache. In the coordinator
path, the parent process prepares GRU tensors before loader workers batch them;
batch iteration does not request raw frames. The cache is process-local;
separate parallel training processes each build their own raw-frame cache.
After reading the shared plan, each LightGBM direction preloads prepared ticker
frames once and reuses them across selector, walk-forward, and final-holdout
partitions. This uses additional memory while avoiding repeated feature and
label computation; see the [LightGBM notes](train_lgb/main.md).
LightGBM trains on individual rows. GRU trains on valid same-session sequences
and attaches each label to its endpoint. Its loader combines ticker windows
into globally shuffled batches through vectorized dataset fetching. GRU runtime
precision may use hardware-supported bfloat16 autocast on CPU or CUDA; the CUDA
path still needs validation-metric and prediction comparison against float32.
See the [LightGBM notes](train_lgb/main.md) for shared-plan use and the
[GRU notes](train_gru/main.md) for loader behavior and the CUDA comparison TODO. The
[sequence-builder notes](train_gru/dataBuilder/gru_sequence_builder.md) describe window
boundaries and context rows.

## Specialist stages

Long and short wrappers bind direction while sharing each model-family trainer:
[LightGBM](train_lgb/main.md) and [GRU](train_gru/main.md). Each specialist
selects its training settings on chronological validation data, then creates a
fresh model for each OOS fold using only earlier dates. After OOS generation,
it refits before the final holdout with the selected rounds or epoch fixed. The
final checkpoint is saved before OOS and final-holdout prediction streams are
written, so each prediction manifest records the checkpoint used by that run.
GRU predictions require a full valid same-session sequence.

## OOS predictions and PPO

Each specialist writes OOS and final-holdout predictions with ticker,
timestamp, market context, fold ID, and exclusive training cutoff. Manifests
store schemas and checkpoint hashes. [`oos_data.py`](rl/oos_data.py) joins only
aligned predictions and verifies provenance; PPO rejects missing, stale, or
mismatched streams.

PPO fits on the earlier 80% of OOS sessions and selects its policy on the later
20%. It saves a candidate only when selection reward beats the flat baseline.
It then reports results on available final-holdout episodes; that report does
not gate saving. The [PPO trainer notes](train_rl/main.md) describe checkpoint
selection and validation. The [simulation contract](trading_env.md) documents
observations, actions, and reward assumptions.

The simulator uses close-to-close returns, a 60-bar cap, estimated 5 bp one-way
costs, disagreement entry costs, and drawdown penalties. It does not model
intrabar ordering, spread, market impact, partial fills, or broker execution.

## Coordinator behavior and failure handling

The [sequential runner](train_master/sequence_runner.py) runs download,
direction groups, then PPO in order. The [parallel runner](train_master/parallel_runner.py)
starts selected stages in tmux sessions and stores separate logs and status
files under `.run_cache/training-logs/<run-id>/`. The
[stage selector](train_master/selector_helper.py) parses mode and stage choices;
[`tmux_helper.py`](train_master/tmux_helper.py) manages worker sessions.

Partial ticker-download failures warn and training continues with available
data. A download-only command fails if any ticker download fails. Long and
short groups run independently; LightGBM runs before GRU within each group,
and peer specialists continue after a failure. PPO runs only after selected
base stages succeed. A PPO-only command uses current OOS files. The coordinator
returns failure if a required stage fails.

Tmux workers are bootstrapped through [`train_master/main.py`](train_master/main.py)
so they load the repository environment before dispatch. Each worker writes
its exit status even when a stage fails; the parent collects results from all
workers. Running the coordinator itself inside tmux lets it continue waiting
after an SSH connection closes.

## Artifacts and deployment

Artifacts live under `src/trade_ai/model/.run_cache/`:

- `long/` and `short/` contain LightGBM checkpoints and schema sidecars, plus
  GRU checkpoints.
- `rl/meta_agent.zip` and `rl/meta_agent.schema.json` contain the policy and
  its observation/action contract.
- `rl/oos/` contains each specialist's OOS and final-holdout CSVs with schema
  sidecars.

The model manager validates trading, feature, label, direction, and ordered
input schemas. It loads PPO only when its observation/action contract matches
and its recorded hashes match all four base checkpoints. Updating a base model
invalidates the existing policy until PPO is retrained against those
checkpoints.

Training does not initialize the inference model manager, back up or unload
serving models, or reload artifacts in the running app. Run training on the
training host, deploy artifacts to the inference host, then restart or reload
that service. The final holdout is a report, not evidence of live profitability;
repeated tuning after viewing it can contaminate it.
