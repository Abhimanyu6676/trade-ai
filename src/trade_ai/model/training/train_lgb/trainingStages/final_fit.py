from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np

from trade_ai.config.trading_config import (
    SCHEMA_VERSION,
    Direction,
    model_artifact_paths,
)
from trade_ai.logger import logger
from trade_ai.model.features import FEATURE_SCHEMA_VERSION, LGB_MODEL_INPUT_COLUMNS

from ...labeling import LABEL_SCHEMA_VERSION
from ...rl.oos_data import merge_oos_predictions, sha256_file, write_oos_predictions
from ...training_types import WalkForwardPlan_t, predictionProbabilities_t
from ...util import atomic_write_json
from ..dataBuilder.lgb_cache_provide import collect_lgb_partitions_from_cache
from ..dataBuilder.lgb_data_loader import make_lgb_DataLoader
from ..helper import atomic_booster_save
from ..lgb_data_types import LightGBMSelectionResult, LightGBMTickerCacheMap


@dataclass
class finalFitStageReturn_t:
    final_model: lgb.Booster
    predictionsData: predictionProbabilities_t


def run_final_fit(
    *,
    ticker_cache: LightGBMTickerCacheMap,
    WalkForwardPlan: WalkForwardPlan_t,
    direction: Direction,
    categorical_features: list[str],
    model_params: dict[str, Any],
    selected_iterations: int,
    selection: LightGBMSelectionResult,
    save_predictions: bool = True,
    save_model: bool = True,
) -> finalFitStageReturn_t:

    # DES: prepare data for Final Fit
    final_parts = collect_lgb_partitions_from_cache(
        ticker_cache,
        direction,
        {
            "final_fit": (None, WalkForwardPlan.final_holdout_start, True, False),
            "final_holdout": (WalkForwardPlan.final_holdout_start, None, False, True),
        },
    )
    final_train = final_parts["final_fit"]
    final_holdout = final_parts["final_holdout"]
    final_train_data = make_lgb_DataLoader(final_train, categorical_features)

    # DES: Refit with the selected iteration count, leaving the newest dates untouched.

    model = lgb.train(
        model_params,
        final_train_data,
        num_boost_round=selected_iterations,
    )

    # DES: Run prediction on final fit model

    holdout_probabilities = np.asarray(
        model.predict(final_holdout.features), dtype=np.float64
    )

    # DES: Persist final-holdout forecasts with their provenance.

    holdout_metadata = final_holdout.metadata.copy()
    holdout_metadata["fold_id"] = "final_holdout"
    holdout_metadata["model_training_cutoff"] = (
        WalkForwardPlan.final_holdout_start.date().isoformat()
    )

    if save_predictions:
        final_prediction_path = write_oos_predictions(
            direction=direction,
            family="lgb",
            mergedFrame=merge_oos_predictions(holdout_metadata, holdout_probabilities),
            partition="final",
        )
        logger.info(
            "Saved %s LGB final prediction streams at path: %s",
            direction,
            final_prediction_path,
        )

    # DES: Save model & schema mapping details

    # Save schema mapping details
    if save_model:
        model_path, schema_path = model_artifact_paths(direction, "lgb")
        if schema_path is None:
            raise RuntimeError("LightGBM training requires a schema sidecar path.")
        model_path.parent.mkdir(parents=True, exist_ok=True)

        # save model
        atomic_booster_save(model, model_path)

        logger.info(
            "Saved refit %s LightGBM artifact from %d rows through %s to %s",
            direction,
            len(final_train.features),
            WalkForwardPlan.final_holdout_start.date(),
            model_path,
        )

        schema = {
            "trading_schema_version": SCHEMA_VERSION,
            "direction": direction,
            "checkpoint_sha256": sha256_file(model_path),
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "label_schema_version": LABEL_SCHEMA_VERSION,
            "feature_columns": list(LGB_MODEL_INPUT_COLUMNS),
            "objective": "multiclass",
            "class_mapping": {0: -1, 1: 0, 2: 1},
            "selection_best_iteration": selected_iterations,
            "final_fit_rows": len(final_train.features),
            "final_fit_cutoff": WalkForwardPlan.final_holdout_start.date().isoformat(),
            "walk_forward_folds": len(WalkForwardPlan.oos_folds),
            "train_multi_logloss": selection.train_multi_logloss,
            "validation_multi_logloss": selection.validation_multi_logloss,
            "class_prior_validation_multi_logloss": (
                selection.class_prior_validation_multi_logloss
            ),
        }
        # save schema
        atomic_write_json(schema_path, schema)
        logger.info(
            "Saved %s LightGBM model schema configuration to %s", direction, schema_path
        )

    return finalFitStageReturn_t(
        model,
        predictionProbabilities_t(
            partition="final",
            metadata=holdout_metadata,
            probabilities=holdout_probabilities,
        ),
    )
