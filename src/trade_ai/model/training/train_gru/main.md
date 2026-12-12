# GRU trainer

[`main.py`](main.py) trains the shared long or short GRU specialist. The
[training lifecycle guide](../training.md) owns the shared split, OOS, and
artifact sequence; these notes describe this trainer's implementation.

## Data and batches

- [`dataBuilder/gru_sequence_builder.py`](dataBuilder/gru_sequence_builder.py)
  finds windows contained within one calendar date. The shared sequence length
  default lives in [`gru_training_config.py`](gru_training_config.py). See the
  [sequence notes](dataBuilder/gru_sequence_builder.md) for training and
  inference boundaries.
- [`../trainingDataUtility/walkForwardPlanClass.py`](../trainingDataUtility/walkForwardPlanClass.py)
  builds the shared chronological plan used by GRU and LightGBM, for both
  directions, from eligible dates in the local raw CSVs. The plan cache is
  created when a trainer imports the cache; its session-date set is local to
  plan construction and is not stored afterward. The master coordinator imports
  the GRU trainer when its training stage starts, after any requested download;
  importing the trainer then builds the plan from the available CSVs, before
  `preload_gru_ticker_cache()` requests prepared ticker frames.
  `RawDfCache` loads each ticker on first request, keeps its private source
  frame, and returns deep copies to consumers, protecting cached data from
  mutation. Plan construction requests each configured ticker; later GRU
  preparation requests use those cached frames.
- GRU DataLoader workers receive prepared tensor datasets and collate batches;
  they do not request raw frames from `RawDfCache`. The cache is process-local,
  so separate parallel direction processes load their own source frames.
- Import or download new data before starting the trainer. CSVs added after
  the plan cache is created are not reflected in that run's split plan; keep
  source CSVs unchanged while training is active.
- The raw-frame cache supplies frames to both the plan builder and
  `prepare_directional_training_frame()`. Each consumer receives a deep copy,
  so its transformations cannot affect another stage's source data.
- The trainer prepares each ticker's model inputs once, caches the arrays, and
  rebuilds chronological partitions from that cache for validation, OOS folds,
  and final fitting.
- `collect_gru_partitions_from_cache()` raises if any requested partition has
  no valid sequences, before that partition reaches a loader or prediction step.
- Fit windows use `GRU_TRAIN_WINDOW_STRIDE = 4`; validation, OOS, and final
  predictions use every eligible endpoint.
- [`dataBuilder/gru_sliding_window_dataset.py`](dataBuilder/gru_sliding_window_dataset.py)
  stores per-ticker windows. Its `ConcatSlidingWindowDataset` maps global
  shuffled indices to those datasets and gathers each sub-batch through
  `__getitems__`, preserving sampler order across tickers.
- [`dataBuilder/gru_cache_provider.py`](dataBuilder/gru_cache_provider.py)
  prepares the per-ticker cache and rebuilds date partitions from it.
- [`dataBuilder/gru_data_loader.py`](dataBuilder/gru_data_loader.py) combines
  ticker datasets into the training and prediction DataLoaders.
- Batch size is at least 2,048; CPU runs use two persistent data-loader
  workers and cap PyTorch intra-op threads at half the logical CPU count.
- [`gru_training_config.py`](gru_training_config.py) owns GRU epoch limits,
  early-stopping patience, fit-window stride, batch defaults, and CPU worker
  count. [`../training_config.py`](../training_config.py) owns walk-forward
  split fractions and fold count.
- [`trainingStages/selection.py`](trainingStages/selection.py) creates the
  disposable selector model, owns the epoch loop and per-epoch validation, and
  returns the best epoch plus train, validation, and class-prior validation
  losses using the same metric names as LightGBM. Its validation log reports
  accuracy separately for stop-loss, timeout, and target labels, with each
  class's correct count and support. GRU reports the class-prior metric without
  using it as a selection gate.
- [`trainingStages/walk_forward_folds.py`](trainingStages/walk_forward_folds.py)
  builds each fold's partitions, trains its fresh model, and combines the OOS
  prediction outputs for downstream PPO training.
- [`trainingStages/final_fit.py`](trainingStages/final_fit.py) fits the final
  model with the selected epoch count, saves the checkpoint, and returns
  final-holdout predictions. The main trainer writes OOS and final prediction
  streams after the checkpoint is saved so their manifests match that model.
- [`helper.py`](helper.py) owns prediction helpers, checkpoint saving, and
  runtime precision selection. [`epoch_utils.py`](epoch_utils.py) owns shared
  per-epoch batch processing and fixed-epoch fitting. It
  enables bfloat16 autocast when the selected CPU or CUDA device reports
  support; otherwise model operations use float32. Model parameters and
  optimizer state remain float32, while autocast chooses the operations run in
  bfloat16.
- CUDA autocast can change training and validation numerics, epoch selection,
  and predictions relative to float32. **TODO:** on a CUDA device, compare
  validation loss/accuracy and final predictions against a float32 run before
  treating the CUDA path as accuracy-equivalent.
- [`tests/_test_gru_concat_sliding_window_dataset.py`](../tests/_test_gru_concat_sliding_window_dataset.py)
  is a manual benchmark and bit-for-bit batch comparison against
  `ConcatDataset`. [`tests/_test_directional_data.py`](../tests/_test_directional_data.py)
  compares eligible session dates from raw and prepared data.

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
