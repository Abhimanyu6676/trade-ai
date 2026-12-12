from dataclasses import dataclass

import numpy as np
import pandas as pd

from trade_ai.model.training.rl.oos_data import PredictionPartition


@dataclass(frozen=True)
class WalkForwardPlan_t:
    """Shared whole-session boundaries for selection, PPO folds, and holdout."""

    validation_start: pd.Timestamp
    oos_start: pd.Timestamp
    final_holdout_start: pd.Timestamp
    oos_folds: tuple[tuple[pd.Timestamp, pd.Timestamp], ...]


@dataclass(frozen=True)
class predictionProbabilities_t:
    """Hold the concatenated OOS metadata and probabilities from all folds."""

    partition: PredictionPartition
    metadata: pd.DataFrame
    probabilities: np.ndarray
