"""LightGBM selector fitting and validation stage."""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from trade_ai.config.trading_config import Direction
from trade_ai.logger import logger

from ...training_types import WalkForwardPlan_t
from ..dataBuilder.lgb_cache_provide import collect_lgb_partitions_from_cache
from ..dataBuilder.lgb_data_loader import make_lgb_DataLoader
from ..lgb_data_types import LightGBMTickerCacheMap


@dataclass(frozen=True)
class LightGBMSelectionResult:
    """Return only the selector values used by later training stages."""

    selected_iterations: int
    train_multi_logloss: float | None
    validation_multi_logloss: float
    class_prior_validation_multi_logloss: float


def select_n_validate(
    *,
    ticker_cache: LightGBMTickerCacheMap,
    direction: Direction,
    WalkForwardPlan: WalkForwardPlan_t,
    categorical_features: list[str],
    model_params: dict[str, object],
) -> LightGBMSelectionResult | None:
    """Fit the selector, evaluate validation performance, and return its best round."""

    # DES: prepare training data for selection & validation stage

    selector_partitions = collect_lgb_partitions_from_cache(
        ticker_cache,
        direction,
        {
            "fit": (None, WalkForwardPlan.validation_start, True, False),
            "validation": (
                WalkForwardPlan.validation_start,
                WalkForwardPlan.oos_start,
                True,
                False,
            ),
        },
    )

    selector_train_partition = selector_partitions["fit"]
    selector_validation_partition = selector_partitions["validation"]

    selector_train_data = make_lgb_DataLoader(
        selector_train_partition,
        categorical_features,
    )

    selector_validation_data = make_lgb_DataLoader(
        selector_validation_partition,
        categorical_features,
        reference=selector_train_data,
    )

    X_train = selector_train_partition.features
    y_train = selector_train_partition.targets
    X_val = selector_validation_partition.features
    y_val = selector_validation_partition.targets

    # Report class totals in the original trade-outcome labels for both splits.
    def class_counts(targets: pd.Series) -> dict[int, int]:
        """Map encoded model labels back to stop, timeout, and target counts."""
        return {
            -1: int((targets == 0).sum()),
            0: int((targets == 1).sum()),
            1: int((targets == 2).sum()),
        }

    logger.info(
        "LightGBM dataset summary: train_rows=%d val_rows=%d features=%d "
        "train_classes=%s val_classes=%s",
        len(X_train),
        len(X_val),
        X_train.shape[1],
        class_counts(y_train),
        class_counts(y_val),
    )

    # Pick the boosting count from the middle chronological validation period.
    logger.info("Training LightGBM model across %d estimators...", 500)
    selection_model = lgb.train(
        model_params,
        selector_train_data,
        num_boost_round=500,
        valid_sets=[selector_train_data, selector_validation_data],
        valid_names=["train", "validation"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=50),
        ],
    )

    train_scores = selection_model.best_score.get("train", {})
    validation_scores = selection_model.best_score.get("validation", {})
    train_metric = train_scores.get("multi_logloss")
    validation_metric = validation_scores.get("multi_logloss")
    train_multi_logloss = float(train_metric) if train_metric is not None else None
    validation_multi_logloss = (
        float(validation_metric) if validation_metric is not None else None
    )
    logger.info(
        "LightGBM training summary: best_iteration=%d train_multi_logloss=%s "
        "validation_multi_logloss=%s",
        selection_model.best_iteration,
        (
            f"{train_multi_logloss:.5f}"
            if train_multi_logloss is not None
            else "unavailable"
        ),
        (
            f"{validation_multi_logloss:.5f}"
            if validation_multi_logloss is not None
            else "unavailable"
        ),
    )

    # Compare validation performance against a baseline using fit-split priors.
    train_class_priors = (
        y_train.value_counts(normalize=True)
        .reindex(range(3), fill_value=0.0)
        .to_numpy(dtype=float)
    )
    validation_labels = y_val.to_numpy(dtype=np.int64)
    baseline_validation_logloss = float(
        -np.log(np.clip(train_class_priors[validation_labels], 1e-15, 1.0)).mean()
    )
    logger.info(
        "Class-prior baseline validation_multi_logloss=%.5f; "
        "model validation_multi_logloss=%s",
        baseline_validation_logloss,
        (
            f"{validation_multi_logloss:.5f}"
            if validation_multi_logloss is not None
            else "unavailable"
        ),
    )

    # Reject the selector before later stages can replace artifacts or emit streams.
    if (
        selection_model.best_iteration < 1
        or validation_multi_logloss is None
        or validation_multi_logloss >= baseline_validation_logloss
    ):
        logger.warning(
            "LightGBM did not beat the class-prior validation baseline; "
            "not replacing the existing checkpoint."
        )
        return None

    # Return just the scalar values needed by fold fitting and schema writing.
    return LightGBMSelectionResult(
        selected_iterations=int(selection_model.best_iteration),
        train_multi_logloss=train_multi_logloss,
        validation_multi_logloss=validation_multi_logloss,
        class_prior_validation_multi_logloss=baseline_validation_logloss,
    )
