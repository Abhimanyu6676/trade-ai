import os
from tempfile import NamedTemporaryFile

import lightgbm as lgb
import numpy as np

from trade_ai.config.trading_config import (
    SCHEMA_VERSION,
    Direction,
    model_artifact_paths,
)
from trade_ai.logger import logger
from trade_ai.model.stock_metadata import METADATA_FEATURE_COLUMNS
from trade_ai.model.training.trainingDataUtility.walkForwardPlanClass import (
    WalkForwardPlanCache,
)

from ...features import FEATURE_SCHEMA_VERSION, LGB_MODEL_INPUT_COLUMNS
from ..labeling import LABEL_SCHEMA_VERSION
from ..rl.oos_data import sha256_file, write_oos_predictions
from ..util import atomic_write_json
from .dataBuilder.lgb_cache_provide import (
    collect_lgb_partitions_from_cache,
    preload_lgb_ticker_cache,
)
from .dataBuilder.lgb_data_loader import make_lgb_DataLoader
from .trainingStages.selection import select_n_validate
from .trainingStages.walk_forward_folds import run_walk_forward_folds


class LGB_TrainingClass:
    """Train one direction-specific LightGBM specialist and its forecast artifacts."""

    def __init__(self, direction: Direction = "long") -> None:
        """Bind the direction used for labels, artifacts, and OOS predictions."""
        # Keep one direction on the instance so every lifecycle stage uses the same contract.
        self.direction: Direction = direction

    def train(self) -> bool:
        """Train, validate, and save this direction's LightGBM model."""
        direction = self.direction
        # Resolve direction-specific output paths before fitting any model.
        model_path, schema_path = model_artifact_paths(direction, "lgb")
        if schema_path is None:
            raise RuntimeError("LightGBM training requires a schema sidecar path.")
        model_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Initializing %s LightGBM training pipeline.", direction)

        # DES-3 create WalkForwardPlan and ticker cache
        plan = WalkForwardPlanCache.plan
        ticker_cache = preload_lgb_ticker_cache(direction)

        # DES-1 Selector and validation stage

        # DES-3 prepare data for selector & validation
        selector_partitions = collect_lgb_partitions_from_cache(
            ticker_cache,
            direction,
            {
                "fit": (None, plan.validation_start, True, False),
                "validation": (
                    plan.validation_start,
                    plan.oos_start,
                    True,
                    False,
                ),
            },
        )
        selector_train_partition = selector_partitions["fit"]
        selector_validation_partition = selector_partitions["validation"]

        # Preserve LightGBM's native categorical handling for market metadata.
        categorical_features: list[str] = list(METADATA_FEATURE_COLUMNS)
        # Build LightGBM's fit and validation dataset inputs before selector training.
        selector_train_data = make_lgb_DataLoader(
            selector_train_partition,
            categorical_features,
        )
        selector_validation_data = make_lgb_DataLoader(
            selector_validation_partition,
            categorical_features,
            reference=selector_train_data,
        )
        params = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "boosting_type": "gbdt",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
        }

        # DES-3 Run Selector & validation stage
        # Stop when the isolated selector fails its validation baseline gate.
        selection = select_n_validate(
            selector_train_partition,
            selector_validation_partition,
            selector_train_data,
            selector_validation_data,
            params,
        )
        if selection is None:
            return False
        selected_iterations = selection.selected_iterations
        # Release selector datasets before fold collection allocates its own frames.
        del (
            selector_train_data,
            selector_validation_data,
            selector_train_partition,
            selector_validation_partition,
            selector_partitions,
        )

        # DES-1 walk-forward OOS folds stage

        # Generate frozen, expanding-fold predictions for downstream PPO training.
        oos_predictions = run_walk_forward_folds(
            ticker_cache,
            direction,
            plan,
            selected_iterations,
            params,
            categorical_features,
        )

        # DES-1 Final Fit stage

        # DES-3 prepare data for Final Fit
        final_parts = collect_lgb_partitions_from_cache(
            ticker_cache,
            direction,
            {
                "final_fit": (None, plan.final_holdout_start, True, False),
                "final_holdout": (plan.final_holdout_start, None, False, True),
            },
        )
        final_train = final_parts["final_fit"]
        final_holdout = final_parts["final_holdout"]
        final_train_data = make_lgb_DataLoader(final_train, categorical_features)

        # Refit with the selected iteration count, leaving the newest dates untouched.
        model = lgb.train(
            params,
            final_train_data,
            num_boost_round=selected_iterations,
        )

        holdout_metadata = final_holdout.metadata.copy()
        holdout_metadata["fold_id"] = "final_holdout"
        holdout_metadata["model_training_cutoff"] = (
            plan.final_holdout_start.date().isoformat()
        )
        holdout_probabilities = np.asarray(
            model.predict(final_holdout.features), dtype=np.float64
        )
        # Replace the checkpoint atomically only after serialization succeeds.
        temporary_model_path: str | None = None
        try:
            with NamedTemporaryFile(
                suffix=model_path.suffix,
                dir=model_path.parent,
                delete=False,
            ) as temporary_model:
                temporary_model_path = temporary_model.name
            model.save_model(temporary_model_path)
            os.replace(temporary_model_path, model_path)
        finally:
            if temporary_model_path and os.path.exists(temporary_model_path):
                os.unlink(temporary_model_path)
        logger.info(
            "Saved refit %s LightGBM artifact from %d rows through %s to %s",
            direction,
            len(final_train.features),
            plan.final_holdout_start.date(),
            model_path,
        )

        # Save schema mapping details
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
            "final_fit_cutoff": plan.final_holdout_start.date().isoformat(),
            "walk_forward_folds": len(plan.oos_folds),
            "train_multi_logloss": selection.train_multi_logloss,
            "validation_multi_logloss": selection.validation_multi_logloss,
            "class_prior_validation_multi_logloss": (
                selection.class_prior_validation_multi_logloss
            ),
        }
        atomic_write_json(schema_path, schema)
        logger.info(
            "Saved %s LightGBM model schema configuration to %s", direction, schema_path
        )
        # Persist walk-forward and final-holdout forecasts with their provenance.
        write_oos_predictions(
            direction,
            "lgb",
            oos_predictions.metadata,
            oos_predictions.probabilities,
            partition="oos",
        )
        write_oos_predictions(
            direction,
            "lgb",
            holdout_metadata,
            holdout_probabilities,
            partition="final",
        )
        return True
