from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class WalkForwardPlan_t:
    """Shared whole-session boundaries for selection, PPO folds, and holdout."""

    validation_start: pd.Timestamp
    oos_start: pd.Timestamp
    final_holdout_start: pd.Timestamp
    oos_folds: tuple[tuple[pd.Timestamp, pd.Timestamp], ...]
