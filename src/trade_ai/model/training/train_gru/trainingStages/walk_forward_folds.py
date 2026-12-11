"""GRU walk-forward fold fitting and OOS prediction stage."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from trade_ai.config.trading_config import Direction
from trade_ai.logger import logger
from trade_ai.model.training.training_types import (
    WalkForwardPlan_t,
)

from ..dataBuilder.gru_cache_provider import collect_gru_partitions_from_cache
from ..dataBuilder.gru_data_loader import make_gru_DataLoader
from ..epoch_utils import fit_gru_fixed_epochs
from ..gru_data_types import GRUTickerCacheMap
from ..helper import (
    predict_gru_partition,
)


@dataclass(frozen=True)
class WalkForwardPredictions:
    """Hold the concatenated OOS metadata and probabilities from all folds."""

    metadata: pd.DataFrame
    probabilities: np.ndarray


def run_walk_forward_folds(
    ticker_cache: GRUTickerCacheMap,
    direction: Direction,
    plan: WalkForwardPlan_t,
    feature_count: int,
    best_epoch: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    sequence_length: int,
) -> WalkForwardPredictions:
    """Train each expanding fold and combine its OOS prediction outputs."""
    oos_metadata_parts: list[pd.DataFrame] = []
    oos_probability_parts: list[np.ndarray] = []

    # Process one fold at a time so fold datasets and models can be reclaimed.
    for fold_index, (fold_start, fold_end) in enumerate(plan.oos_folds, start=1):
        fold_partitions = collect_gru_partitions_from_cache(
            ticker_cache,
            direction,
            sequence_length,
            {
                "fit": (None, fold_start, True, False),
                "oos": (fold_start, fold_end, False, True),
            },
        )

        fold_train_partition = fold_partitions["fit"]

        fold_train_data = make_gru_DataLoader(
            fold_train_partition, batch_size, True, device
        )
        fold_model = fit_gru_fixed_epochs(
            fold_train_data,
            feature_count,
            best_epoch,
            learning_rate,
            device,
            seed=42 + fold_index,
            stage="OOS",
        )

        del (fold_train_partition, fold_train_data)

        fold_metadata, fold_probabilities = predict_gru_partition(
            fold_model,
            fold_partitions["oos"],
            batch_size,
            device,
        )
        fold_metadata["fold_id"] = f"fold_{fold_index}"
        fold_metadata["model_training_cutoff"] = fold_start.date().isoformat()
        oos_metadata_parts.append(fold_metadata)
        oos_probability_parts.append(fold_probabilities)
        logger.info(
            "%s GRU walk-forward fold %d/%d: fit tickers=%d OOS rows=%d "
            "OOS dates=%s..%s",
            direction,
            fold_index,
            len(plan.oos_folds),
            len(fold_partitions["fit"]),
            len(fold_metadata),
            fold_start.date(),
            (fold_end - pd.Timedelta(days=1)).date(),
        )
        # Fold datasets and their model can be reclaimed before constructing the
        # next fold.
        del fold_partitions, fold_model, fold_metadata, fold_probabilities

    return WalkForwardPredictions(
        metadata=pd.concat(oos_metadata_parts, ignore_index=True),
        probabilities=np.concatenate(oos_probability_parts, axis=0),
    )
