# Archived GRU trainers

These trainers were moved out of the active training package and are retained
for historical comparison only. The active trainer is
[`main.py`](../main.py).

## Legacy per-ticker trainer

[`train_gru_legacy.py`](train_gru_legacy.py) preserves the earlier per-ticker GRU training path. It
uses stride-1 sequence endpoints, float32 execution, and a default batch size
of 256. It writes checkpoints and prediction streams to the standard GRU
artifact paths. Running it replaces the checkpoint and prediction streams for
the selected direction.

It was invoked directly for a direction with:

```sh
uv run python -m trade_ai.model.training.train_gru.stale.train_gru_legacy --direction long
```

## Cached stride-1 comparison trainer

[`train_gru_mild_optmized.py`](train_gru_mild_optmized.py) caches prepared features and vectorizes window
fetching while retaining stride-1 endpoints and float32 execution. Its default
batch size is 2,048. It stores comparison artifacts under
`src/trade_ai/model/.run_cache/experiments/train_gru_mild_optmized/`, separate
from the standard inference artifact paths.

It was invoked directly for a direction with:

```sh
uv run python -m trade_ai.model.training.train_gru.stale.train_gru_mild_optmized --direction long
```

Both modules use the same direction-specific feature and label preparation,
same-session sequence length, chronological partitions, and validation/OOS
workflow as the active trainer, but their fit sampling and artifact handling
differ as described above.
