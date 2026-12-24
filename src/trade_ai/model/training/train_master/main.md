# Training coordinator

[`main.py`](main.py) is the command-line entry point. It loads repository
environment settings, selects a runner, parses the requested stages, then
dispatches the work. Use the
[training lifecycle guide](../training.md) for the full stage order and failure
behavior.

## Components

- [`selector_helper.py`](selector_helper.py) parses runner and stage options,
  presents interactive selectors, and returns a `TrainingCommand`.
- [`sequence_runner.py`](sequence_runner.py) runs selected stages in the current
  process and orders LightGBM before GRU within each direction.
- [`parallel_runner.py`](parallel_runner.py) runs selected direction workers
  through tmux and collects each worker's exit status.
- [`tmux_helper.py`](tmux_helper.py) creates, monitors, and joins worker
  sessions.
- [`util.py`](util.py) provides shared stage timing and exception handling.

The coordinator registers direction-specific wrappers from
[`train_long_lgb.py`](../long/train_long_lgb.py),
[`train_long_gru.py`](../long/train_long_gru.py),
[`train_short_lgb.py`](../short/train_short_lgb.py), and
[`train_short_gru.py`](../short/train_short_gru.py), then dispatches the shared
PPO trainer from [`train_rl/main.py`](../train_rl/main.py). The wrappers keep
direction-specific artifacts isolated while reusing the shared model-family
implementations.

The sequential runner loads the active training version and session from
Firestore, then looks up each selected base model in the active version's
`models` subcollection. Missing records allow training. LightGBM creates and
updates a model record; GRU does not currently persist one. An in-progress
LightGBM record is rejected unless the direct runner is invoked with
`resume_training=True`; completed records are skipped. The
`train_master/main.py` entry point does not parse or pass a resume selection,
while the direct `sequence_runner` entry point accepts `--resume`.

LightGBM persists selection, fold, and final-fit outputs and marks its model
record `FINISHED` after saving prediction streams. Session status is not yet
marked `FINISHED`; a TODO in `sequence_runner.py` specifies that successful
PPO training should mark overall session completion. See the [training
lifecycle guide](../training.md) and [Firestore notes](../../db/firestore.md)
for the current recovery boundary.

Mode and stage flags are documented with runnable examples in the
[training guide](../training.md).

The coordinator may import the selected runner before downloading. Each runner
invokes direction-specific trainer wrappers only after its requested download
stage finishes; the trainer import then initializes the walk-forward plan from
the available local CSVs. See the [training flow diagram](../trainingFlow.md).
