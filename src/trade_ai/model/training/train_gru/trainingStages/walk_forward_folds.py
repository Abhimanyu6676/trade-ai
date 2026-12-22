"""GRU walk-forward fold fitting and OOS prediction stage."""

import numpy as np
import pandas as pd
import torch

from trade_ai.config.trading_config import Direction
from trade_ai.logger import logger
from trade_ai.model.training.training_types import (
    WalkForwardPlan_t,
    predictionProbabilities_t,
)

from ...rl.oos_data import merge_oos_predictions, write_oos_predictions
from ..dataBuilder.gru_cache_provider import collect_gru_partitions_from_cache
from ..dataBuilder.gru_data_loader import make_gru_DataLoader
from ..epoch_utils import fit_gru_fixed_epochs
from ..gru_data_types import GRUTickerCacheMap
from ..helper import (
    predict_gru_partition,
)


def _train_one_walk_forward_fold(
    *,
    ticker_cache: GRUTickerCacheMap,
    direction: Direction,
    sequence_length: int,
    batch_size: int,
    feature_count: int,
    learning_rate: float,
    best_epoch: int,
    device: torch.device,
    WalkForwardPlan: WalkForwardPlan_t,
    fold_index: int,
    fold_start: pd.Timestamp,
    fold_end: pd.Timestamp,
) -> tuple[pd.DataFrame, np.ndarray]:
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

    logger.info(
        "%s GRU walk-forward fold %d/%d: fit tickers=%d OOS rows=%d OOS dates=%s..%s",
        direction,
        fold_index,
        len(WalkForwardPlan.oos_folds),
        len(fold_partitions["fit"]),
        len(fold_metadata),
        fold_start.date(),
        (fold_end - pd.Timedelta(days=1)).date(),
    )

    return fold_metadata, fold_probabilities


def run_walk_forward_folds(
    *,
    ticker_cache: GRUTickerCacheMap,
    direction: Direction,
    WalkForwardPlan: WalkForwardPlan_t,
    feature_count: int,
    best_epoch: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    sequence_length: int,
    save_predictions: bool = True,
) -> predictionProbabilities_t:
    """Train each expanding fold and combine its OOS prediction outputs."""
    oos_metadata_parts: list[pd.DataFrame] = []
    oos_probability_parts: list[np.ndarray] = []

    # Process one fold at a time so fold datasets and models can be reclaimed.
    for fold_index, (fold_start, fold_end) in enumerate(
        WalkForwardPlan.oos_folds, start=1
    ):
        fold_metadata, fold_probabilities = _train_one_walk_forward_fold(
            ticker_cache=ticker_cache,
            direction=direction,
            sequence_length=sequence_length,
            batch_size=batch_size,
            feature_count=feature_count,
            learning_rate=learning_rate,
            best_epoch=best_epoch,
            device=device,
            WalkForwardPlan=WalkForwardPlan,
            fold_index=fold_index,
            fold_start=fold_start,
            fold_end=fold_end,
        )

        oos_metadata_parts.append(fold_metadata)
        oos_probability_parts.append(fold_probabilities)

    oos_prediction_metadata = pd.concat(oos_metadata_parts, ignore_index=True)
    oos_prediction_probabilities = np.concatenate(oos_probability_parts, axis=0)

    if save_predictions:
        oos_prediction_path = write_oos_predictions(
            direction=direction,
            family="gru",
            partition="oos",
            mergedFrame=merge_oos_predictions(
                oos_prediction_metadata, oos_prediction_probabilities
            ),
        )
        logger.info(
            "Saved %s GRU oos prediction streams at path: %s",
            direction,
            oos_prediction_path,
        )

    return predictionProbabilities_t(
        partition="oos",
        metadata=oos_prediction_metadata,
        probabilities=oos_prediction_probabilities,
    )
