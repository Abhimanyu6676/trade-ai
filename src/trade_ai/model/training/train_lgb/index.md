# LightGBM trainer

[`index.py`](index.py) contains the shared `LGB_TrainingClass` used for both
directions. [`train_long_lgb.py`](../long/train_long_lgb.py) and
[`train_short_lgb.py`](../short/train_short_lgb.py) bind direction-specific
labels and artifact paths. The
[training lifecycle guide](../training.md) owns stage order and shared split
rules.

## Training flow

1. Build one pooled chronological session plan for the configured ticker
   universe.
2. Prepare direction-specific features and labels through
   [`util.py`](../util.py), then select boosting rounds on the validation
   period.
3. Keep `Cap` and `Sector` as LightGBM categorical inputs. Reject the run when
   validation multi-logloss does not beat the training class-prior baseline;
   the existing checkpoint and prediction streams remain untouched.
4. Train a fresh model for each expanding OOS fold and produce a final model
   using the selected boosting count.
5. Atomically save the checkpoint, write its schema sidecar, and write OOS and
   final-holdout prediction streams for PPO.

The checkpoint records the ordered
[`LGB_MODEL_INPUT_COLUMNS`](../../features.py) schema and class mapping
`0 → -1`, `1 → 0`, `2 → 1`. Prediction-stream manifests also record the
checkpoint hash so PPO can reject stale forecasts.
