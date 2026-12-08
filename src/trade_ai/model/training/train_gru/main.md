# GRU trainer

[`main.py`](main.py) trains the shared long or short GRU specialist. The
[training lifecycle guide](../training.md) owns the shared split, OOS, and
artifact sequence; these notes describe this trainer's implementation.

## Data and batches

- [`gru_sequence_builder.py`](gru_sequence_builder.py) provides the shared
  30-candle default and finds windows contained within one calendar date. See
  the [sequence notes](gru_sequence_builder.md) for training and inference
  boundaries.
- The trainer prepares each ticker's model inputs once, caches the arrays, and
  rebuilds chronological partitions from that cache for validation, OOS folds,
  and final fitting.
- Fit windows use `TRAIN_WINDOW_STRIDE = 4`; validation, OOS, and final
  predictions use every eligible endpoint.
- Ticker datasets are combined and fit samples are globally shuffled. Batch
  size is at least 2,048; CPU runs use two persistent data-loader workers and
  cap PyTorch intra-op threads at half the logical CPU count.
- [`helper.py`](helper.py) enables CPU bfloat16 autocast only when supported
  hardware is detected. Otherwise the trainer uses float32.

## Epoch selection and refits

The selector trains for 5 to 20 epochs and uses chronological validation loss
to choose the epoch count. It stops after three epochs without improvement once
the five-epoch minimum is reached. Each of the four expanding OOS folds then
fits a fresh model for that selected count. The final model is refit before the
newest 10% holdout, which is forecast once for reporting.

The checkpoint stores its direction, ordered feature names, schema versions,
selection metrics, fold count, and final-fit cutoff. OOS and final-holdout
probabilities are written through [`rl/oos_data.py`](../rl/oos_data.py) with
fold and training-cutoff provenance.

## Entry points

The master coordinator calls direction-specific wrappers:

- [`train_long_gru.py`](../long/train_long_gru.py)
- [`train_short_gru.py`](../short/train_short_gru.py)

For a direct run, [`main.py`](main.py) accepts `--direction long|short`, `--epochs`,
`--sequence-length`, `--batch-size`, and `--learning-rate`:

```sh
# Train the long-side specialist with the default sequence and batch sizes.
uv run python -m trade_ai.model.training.train_gru.main --direction long
```

The GRU refactor constraints are in
[`breakdown_rules.md`](breakdown_rules.md).
