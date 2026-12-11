from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .dataBuilder.gru_sliding_window_dataset import SlidingWindowDataset

GRUDatasetPartition = dict[str, tuple[SlidingWindowDataset, pd.DataFrame]]


@dataclass(frozen=True)
class GRUTickerCache:
    """Keep only the reusable arrays needed to rebuild every GRU date split."""

    features: torch.Tensor
    targets: np.ndarray
    session_dates: np.ndarray
    timestamps: pd.Series
    metadata_frame: pd.DataFrame
    valid_starts: np.ndarray


GRUTickerCacheMap = dict[str, GRUTickerCache]
