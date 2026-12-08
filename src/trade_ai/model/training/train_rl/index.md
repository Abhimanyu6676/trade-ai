# PPO trainer

[`index.py`](index.py) trains one policy over the four frozen directional
specialists. The complete order of training stages is in the
[training lifecycle guide](../training.md); observation and action meanings
are in the [trading environment notes](../trading_env.md).

## Inputs and selection

The trainer loads aligned walk-forward predictions from
[`rl/oos_data.py`](../rl/oos_data.py). It checks each stream's schema, class
order, provenance, and checkpoint hash against the current four base models.
OOS sessions are split chronologically: the earlier 80% fits PPO, and the
later 20% is reserved for policy selection.

Stable-Baselines3's `EvalCallback` tracks candidate checkpoints using up to ten
selection episodes per evaluation. After fitting, the chosen candidate is run
deterministically across every selection episode. The trainer keeps it only
when mean selection reward is above the flat, zero-reward baseline. It then
reports the final-holdout episodes; that report does not decide whether the
policy is saved.

## Artifacts and provenance

Before fitting, the trainer hashes all four base checkpoints. It checks those
hashes again before saving so a policy cannot be paired with base models that
changed during training. The policy archive is replaced atomically, followed
by an atomic schema sidecar containing the observation/action contract,
checkpoint hashes, selection metrics, final report, seed, and schema versions.

The master coordinator invokes `train_meta_agent()` after selected base stages
succeed. This module has no standalone command-line parser; use the coordinator
with `--meta_ensemble` as documented in the
[training guide](../training.md).
