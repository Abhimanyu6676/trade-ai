# Firestore training state

The training coordinator uses Firestore to track the active training version
and per-model lifecycle state. The adapters and schemas live in
[`firestore_collection_builder.py`](firestore_collection_builder.py),
[`main.py`](main.py), and [`schema.py`](schema.py); the in-process state
wrapper lives in [`state_store.py`](state_store.py).

## Access setup

Give the credential file read/write permission for its owner only. From the
repository root, run:

```bash
chmod 600 src/trade_ai/db/firestore-key.json
```

Do not commit the credential file or print its contents in logs.

## Collection layout

Training records use the `TRADE_AI_TRAINING` collection:

- `ACTIVE_TRAINING_SESSION` stores `ACTIVE_UNIQUE_VERSION`, the active
  `SCHEMA_VERSION_FEATURE_SCHEMA_VERSION_LABEL_SCHEMA_VERSION` tuple. When
  absent, the store attempts to create it with `1_1_1`.
- A session document uses that version tuple as `UNIQUE_VERSION`. It stores
  the active model, session status, and timestamp. Its `model_data` mapping is
  an in-memory convenience and is excluded from Firestore serialization.
- Each model document uses
  `<version>_<model_name>` as `MODEL_UNIQUE_VERSION`. It records model name,
  direction, family, active training stage, stage progress, overall model
  status, and timestamp. LightGBM records can also contain the nested
  `lgb_selection_stage_data` selector result: selected iterations and train,
  validation, and class-prior validation log loss.

The supported model order is `long_lgb`, `long_gru`, `short_lgb`, `short_gru`,
then `meta_ensemble`. Per-model training stages are `selection`, `fold-fit`,
and `final-fit`. Session and model status values are `IN_PROGRESS` and
`FINISHED`.

## Startup and version checks

The state store checks Firestore connectivity and loads the active version
document at import time. A connection failure or an existing version document
that cannot be read raises an error. The coordinator compares the active
version with the local schema, feature, and label versions before loading or
creating the session document. A mismatch stops training; version increments
and migration are still manual.

For each selected base model, the sequential runner looks up its model
document. A missing document is passed to the trainer; LightGBM attempts to
create the initial record. An `IN_PROGRESS` record requires the runner's
`resume_training=True` setting; otherwise the run raises an error. A
`FINISHED` record is skipped. The trainer is responsible for advancing and
persisting its stage and status.

## Current implementation boundary

The database schema and lookup path are in place, but lifecycle recovery is
not complete. The documented coordinator entry point,
[`train_master/main.py`](../model/training/train_master/main.py), does not
parse or pass a resume option. The direct sequential-runner module does parse
`--resume`, but it is not the entry point used by the training guide. The
LightGBM trainer creates a missing model record and persists successful
selection output, merged fold predictions, final-holdout predictions, and the
final Booster in GCS. Later calls restore saved fold or final-fit outputs when
those stages are already recorded. The coordinator persists the LightGBM
model's `FINISHED` status after prediction streams are written. The GRU
wrappers accept the common model-data argument through the coordinator but do
not yet use it to persist progress. The documented coordinator entry point
still does not pass a resume option.
