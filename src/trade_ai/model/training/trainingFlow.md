# Training flow and downstream handoff

This chart shows how the coordinator moves from local ticker data through the
LightGBM and GRU specialists, then hands their forecasts to PPO. The
[training lifecycle guide](training.md) has commands, split rules, and failure
handling; see the [LightGBM](train_lgb/main.md), [GRU](train_gru/main.md), and
[PPO](train_rl/main.md) notes for implementation details.

The specialist path below shows the intended successful lifecycle. Firestore
version and per-model status checks run before specialist dispatch. LightGBM
persists selection, fold predictions, final-holdout predictions, and its final
Booster for stage recovery. GRU stage progress is not yet persisted. See the
[Firestore notes](../../db/firestore.md) for the current boundary.

```mermaid
flowchart TD
    A["train_master/main.py<br/>Choose runner and requested stages"] --> B{"Download requested?"}
    B -- Yes --> C["Finish downloader stage first<br/>Continue with available local CSVs"]
    B -- No --> D["Use local CSVs"]
    C --> E{"Runner mode"}
    D --> E

    E -- "Single-thread" --> F["Run selected direction groups in order:<br/>Long, then Short<br/>Within each: LightGBM, then GRU"]
    E -- "Parallel / tmux" --> G["After download, start selected direction workers together<br/>Each worker runs LightGBM, then GRU"]
    F --> H{"Base specialist stages selected?"}
    G --> H

    H -- Yes --> I["Import the selected direction trainer"]
    I --> J["First trainer import in this process initializes<br/>WalkForwardPlanCache and requests ticker frames from RawDfCache"]
    J --> K["Build shared chronological session plan<br/>Same pooled dates for LightGBM and GRU, long and short"]
    K --> L["Prepare model-and-direction-specific ticker cache<br/>LightGBM: prepared rows<br/>GRU: prepared features and valid same-session sequences"]
    L --> M["Stage 1 — Select and validate<br/>Fit on oldest 55%, select on next 15%<br/>LightGBM selects rounds and applies its baseline gate<br/>GRU selects epoch by validation loss"]
    M --> N["Stage 2 — Walk-forward OOS<br/>Four expanding folds; each fold gets a fresh model<br/>Train on earlier dates, predict its held-out dates"]
    N --> O["Stage 3 — Final fit<br/>Refit with selected rounds or epoch before the newest 10% holdout<br/>Save checkpoint and LightGBM schema"]
    O --> P["Stage 4 — Write prediction streams<br/>Save OOS and final-holdout predictions after checkpoint save<br/>Manifests record its hash"]

    H -- No --> Q{"PPO selected?"}
    P --> Q
    Q -- No --> R["Requested stages finished<br/>Coordinator returns success or failure status"]
    Q -- Yes --> S{"Were base stages selected?"}
    S -- Yes --> T{"Did all selected base stages succeed?"}
    T -- No --> U["Skip PPO and report failed training run"]
    T -- Yes --> V["Load four OOS streams, new or existing<br/>Validate against the current checkpoints"]
    S -- No --> W["PPO-only: load and validate existing OOS streams"]
    V --> X["Join matching ticker/timestamp rows<br/>Check schemas, class order, provenance, checkpoint hashes"]
    W --> X
    X --> Y["Stage 5 — Fit and select PPO<br/>Fit on earlier 80% of OOS sessions<br/>Select policy on later 20%"]
    Y --> Z{"Selection reward beats flat baseline?"}
    Z -- Yes --> AA["Save PPO policy and schema sidecar"]
    Z -- No --> AB["Do not replace PPO policy"]
    AA --> AD["Load final-holdout streams and report episode results<br/>This report does not gate saving"]
    AB --> AD
    AD --> AE["Artifacts are ready for deployment<br/>Copy to inference host and reload/restart service"]
    R --> AF["No automatic deployment or reload occurs"]
```

## What each stage hands downstream

| Stage | Output used by the next stage |
| --- | --- |
| Shared plan | Pooled chronological date boundaries and the four expanding OOS folds. It is process-local; separate tmux direction workers build their own cache after the download barrier. |
| Specialist cache | Direction-specific prepared data. LightGBM partitions rows; GRU partitions valid same-session sequences and uses each sequence endpoint's label. |
| Selector | The selected LightGBM boosting-round count or GRU epoch count. The selector does not use the final holdout. |
| Walk-forward folds | Out-of-sample probabilities plus ticker, timestamp, fold, and training-cutoff metadata for PPO. |
| Final fit | The inference checkpoint, LightGBM schema when applicable, and predictions for the newest untouched holdout. |
| Prediction writer | OOS and final CSV streams with schema sidecars tied to the saved checkpoint hash. PPO rejects missing or stale streams. |
| PPO | A policy trained and selected from aligned OOS rows, plus a final-holdout report. It is not loaded into the running application automatically. |

When `--download` is combined with training, the coordinator waits for that
download stage before invoking the direction trainers. Importing a selected
trainer then initializes the walk-forward plan from the local CSVs through
`RawDfCache`. New CSVs added after that plan is built are not part of the run;
keep source CSVs unchanged while training is active. A partial ticker-download
failure can leave training to continue with available data, while PPO is
skipped if a selected base-model stage fails. The coordinator still attempts
the other selected specialist stages after an individual specialist fails. A
PPO run can use newly written streams for selected models and existing streams
for unselected models, provided all four still match their current checkpoints.
Training does not automatically deploy or reload the artifacts. The numbered
specialist stages show the successful path; when one fails, remaining selected
specialists are still attempted and the coordinator reports the failed run.
