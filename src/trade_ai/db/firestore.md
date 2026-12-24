# Firestore training state

The training coordinator uses Firestore to track the active training version
and per-model lifecycle state. The Firestore adapters live in
[`firestore_collection_builder.py`](firestore_collection_builder.py), schema
definitions live in [`schema.py`](schema.py), and version/session loading
lives in [`state_store.py`](state_store.py).

## Access setup

Give the credential file read/write permission for its owner only. From the
repository root, run:

```bash
chmod 600 src/trade_ai/db/firestore-key.json
```

Do not commit the credential file or print its contents in logs.

## Collection layout

Training records use the `TRADE_AI_TRAINING` collection:

- `ACTIVE_TRAINING_VERSION` stores `ACTIVE_UNIQUE_VERSION`, the active
  `SCHEMA_VERSION_FEATURE_SCHEMA_VERSION_LABEL_SCHEMA_VERSION` tuple. When
  absent, the store attempts to create it with `1_1_1`.
- A session document uses that version tuple as its document ID and
  `UNIQUE_VERSION`. Its schema includes the active model, session status,
  trained model names, and timestamp. Its `model_data` mapping is an
  in-memory convenience and is excluded from Firestore serialization. The
  coordinator currently leaves the active-model and trained-model fields at
  their defaults.
- Model records live in the version's `models` subcollection. Each document
  uses `<version>_<model_name>` as `MODEL_UNIQUE_VERSION`. It records model
  name, direction, family, active training stage, stage progress, overall
  model status, and timestamp. LightGBM records can also contain the nested
  `lgb_selection_stage_data` selector result: selected iterations and train,
  validation, and class-prior validation log loss.

The supported model order is `long_lgb`, `long_gru`, `short_lgb`, `short_gru`,
then `meta_ensemble`. Per-model training stages are `selection`, `fold-fit`,
and `final-fit`. Session and model status values are `IN_PROGRESS` and
`FINISHED`.

## Startup and version checks

The state store checks Firestore connectivity and loads the
`ACTIVE_TRAINING_VERSION` document at import time. A connection failure or an
invalid existing version document raises an error. If the active version is
missing, the store creates it with `1_1_1`. Before training, the coordinator
compares the active version with the local schema, feature, and label versions.
When they differ, it advances the active version only if the previous session
is `FINISHED`, then creates the new session document. An incomplete previous
session stops the run.

For each selected base model, the sequential runner looks up its model
document in the version's `models` subcollection. A missing document allows
training; LightGBM creates the initial record and persists its stage data and
completion status. GRU training does not currently persist model records.
An `IN_PROGRESS` record requires `resume_training=True`; otherwise the
sequential runner raises an error. A `FINISHED` record is skipped. The
documented `train_master/main.py` entry point does not pass a resume option;
the direct `sequence_runner.py` entry point accepts `--resume`.

## Session completion

LightGBM sets its model record to `FINISHED` after it saves the prediction
streams. The session status is not yet updated by the coordinator. A TODO in
`sequence_runner.py` records the intended behavior: mark the session
`FINISHED` after PPO succeeds, since that run follows successful selected base
model stages. Until that update is implemented, automatic version advancement
will stop at an `IN_PROGRESS` session.
