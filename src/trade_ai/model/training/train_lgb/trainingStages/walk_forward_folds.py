"""LightGBM walk-forward fold fitting and OOS prediction stage."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from trade_ai.config.trading_config import Direction
from trade_ai.logger import logger
from trade_ai.model.training.training_types import (
    WalkForwardPlan_t,
    predictionProbabilities_t,
)

from ...rl.oos_data import merge_oos_predictions, write_oos_predictions
from ..dataBuilder.lgb_cache_provide import collect_lgb_partitions_from_cache
from ..dataBuilder.lgb_data_loader import make_lgb_DataLoader
from ..lgb_data_types import LightGBMTickerCacheMap


def _train_one_walk_forward_fold(
    *,
    ticker_cache: LightGBMTickerCacheMap,
    direction: Direction,
    WalkForwardPlan: WalkForwardPlan_t,
    fold_index: int,
    fold_start: pd.Timestamp,
    fold_end: pd.Timestamp,
    selected_iterations: int,
    model_params: dict[str, object],
    categorical_features: list[str],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fit one expanding-window model and return only its OOS output."""

    # DES: Build the fold's fit and OOS data from the shared chronological boundaries.
    fold_parts = collect_lgb_partitions_from_cache(
        ticker_cache,
        direction,
        {
            "fit": (None, fold_start, True, False),
            "oos": (fold_start, fold_end, False, True),
        },
    )
    fold_train = fold_parts["fit"]
    fold_oos = fold_parts["oos"]

    # Fit a fresh model only on rows strictly before this fold's OOS window.
    fold_train_data = make_lgb_DataLoader(fold_train, categorical_features)
    fold_model = lgb.train(
        model_params,
        fold_train_data,
        num_boost_round=selected_iterations,
    )

    # Keep only the provenance and probabilities consumed by the PPO stage.
    fold_metadata = fold_oos.metadata.copy()
    fold_metadata["fold_id"] = f"fold_{fold_index}"
    fold_metadata["model_training_cutoff"] = fold_start.date().isoformat()
    fold_probabilities = np.asarray(
        fold_model.predict(fold_oos.features), dtype=np.float64
    )
    logger.info(
        "%s LightGBM walk-forward fold %d/%d: fit rows=%d OOS rows=%d OOS dates=%s..%s",
        direction,
        fold_index,
        len(WalkForwardPlan.oos_folds),
        len(fold_train.features),
        len(fold_oos.features),
        fold_start.date(),
        (fold_end - pd.Timedelta(days=1)).date(),
    )
    # Returning only these outputs releases fold-local datasets and the model.
    return fold_metadata, fold_probabilities


def run_walk_forward_folds(
    *,
    ticker_cache: LightGBMTickerCacheMap,
    direction: Direction,
    WalkForwardPlan: WalkForwardPlan_t,
    selected_iterations: int,
    model_params: dict[str, object],
    categorical_features: list[str],
    save_predictions: bool = True,
) -> predictionProbabilities_t:
    """Train each expanding fold and combine its OOS prediction outputs."""
    oos_metadata_parts: list[pd.DataFrame] = []
    oos_probability_parts: list[np.ndarray] = []

    # Process one fold at a time so each fit partition can be released afterward.
    for fold_index, (fold_start, fold_end) in enumerate(
        WalkForwardPlan.oos_folds, start=1
    ):
        fold_metadata, fold_probabilities = _train_one_walk_forward_fold(
            ticker_cache=ticker_cache,
            direction=direction,
            WalkForwardPlan=WalkForwardPlan,
            fold_index=fold_index,
            fold_start=fold_start,
            fold_end=fold_end,
            selected_iterations=selected_iterations,
            model_params=model_params,
            categorical_features=categorical_features,
        )
        oos_metadata_parts.append(fold_metadata)
        oos_probability_parts.append(fold_probabilities)

    oos_prediction_metadata = pd.concat(oos_metadata_parts, ignore_index=True)
    oos_prediction_probabilities = np.concatenate(oos_probability_parts, axis=0)

    if save_predictions:
        oos_prediction_path = write_oos_predictions(
            direction=direction,
            family="lgb",
            mergedFrame=merge_oos_predictions(
                oos_prediction_metadata, oos_prediction_probabilities
            ),
            partition="oos",
        )
        logger.info(
            "Saved %s LGB oos prediction streams at path: %s",
            direction,
            oos_prediction_path,
        )

    return predictionProbabilities_t(
        partition="oos",
        metadata=oos_prediction_metadata,
        probabilities=oos_prediction_probabilities,
    )
