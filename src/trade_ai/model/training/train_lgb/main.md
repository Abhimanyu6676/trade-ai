# LightGBM trainer

[`main.py`](main.py) contains the shared `LGB_TrainingClass` used for both
directions. [`train_long_lgb.py`](../long/train_long_lgb.py) and
[`train_short_lgb.py`](../short/train_short_lgb.py) bind direction-specific
labels and artifact paths. The
[training lifecycle guide](../training.md) owns stage order and shared split
rules.

## Training flow

1. Read the shared
   [`WalkForwardPlanCache`](../trainingDataUtility/walkForwardPlanClass.py),
   built from pooled eligible session dates for the configured ticker
   universe. GRU uses the same plan for both directions.
2. After reading the shared plan, preload direction-specific ticker data with
   [`preload_lgb_ticker_cache()`](dataBuilder/lgb_cache_provide.py). Use
   [`collect_lgb_partitions_from_cache()`](dataBuilder/lgb_cache_provide.py) to
   assemble selector, OOS-fold, and final-holdout partitions from the cached
   pandas frames, then prepare model-ready data with
   [`make_lgb_DataLoader()`](dataBuilder/lgb_data_loader.py) before fitting.
   The helper wraps each row partition as a LightGBM `Dataset`; LightGBM manages
   its boosting rounds internally, unlike GRU's batch-iterating data loader.
3. Keep `Cap` and `Sector` as LightGBM categorical inputs. Reject the run when
   validation multi-logloss does not beat the training class-prior baseline;
   the existing checkpoint and prediction streams remain untouched. The
   selector implementation lives in
   [`trainingStages/selection.py`](trainingStages/selection.py).
4. Train a fresh model for each expanding OOS fold using the selected boosting
   count. Fold partitions, fresh-model fits, and combined OOS outputs are
   handled by
   [`trainingStages/walk_forward_folds.py`](trainingStages/walk_forward_folds.py).
5. [`trainingStages/final_fit.py`](trainingStages/final_fit.py) fits and saves
   the final model with the selected boosting count, writes its schema sidecar,
   and returns final-holdout predictions. The main trainer then writes both OOS
   and final-holdout streams, so their manifests record the new checkpoint hash.
   It also stores the final Booster and probabilities in cloud storage for
   recovery when the final-fit stage is already complete.

The checkpoint records the ordered
[`LGB_MODEL_INPUT_COLUMNS`](../../features.py) schema and class mapping
`0 → -1`, `1 → 0`, `2 → 1`. Prediction-stream manifests also record the
checkpoint hash so PPO can reject stale forecasts.

## Firestore stage tracking status

The long and short entry points use the shared active session from
`trainingStore`. `LGB_TrainingClass` looks up the matching model record in
the active version's `models` subcollection and creates it with
`active_stage="selection"` if it is missing. `run_selection_stage()` only
runs selection when the active stage is `selection` and no saved selector
result exists. A successful result is stored in `lgb_selection_stage_data`
before fold training.

The trainer persists fold and final-fit stage data, including the prediction
URIs and final model URI, then sets the model record to `FINISHED` after it
writes the OOS and final-holdout streams. Later calls reload saved fold or
final-fit outputs from GCS so prediction-stream writing can finish after a
restart. Interrupted folds and final fits are retried from their beginning. A
failed selector gate leaves the selector result unsaved so the selection stage
can be retried. Session-level completion remains separate and is pending the
coordinator TODO to mark the session `FINISHED` after PPO succeeds.

`RawDfCache` loads each local ticker CSV on first request, retains its private
source DataFrame, and returns a deep copy to each consumer, including the plan
builder and LightGBM feature preparation. This prevents feature-building
changes from affecting source frames used by other stages. The shared plan
requests every configured ticker, so later preparation uses cached frames.
The cache is process-local; separate parallel direction processes load their
own source frames.
The separate LightGBM ticker cache is direction-specific and retains each
complete prepared frame. Partition collection continues to apply the same date
bounds, fit purge, and non-null target filter; the pandas dtypes preserve
LightGBM's categorical inputs. The prepared frames stay in memory through that
direction's training stages, avoiding repeated feature and label computation.
