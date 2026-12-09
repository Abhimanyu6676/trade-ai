import os
from dataclasses import dataclass
from tempfile import NamedTemporaryFile

import lightgbm as lgb
import numpy as np
import pandas as pd

from trade_ai.config.trading_config import (
    SCHEMA_VERSION,
    Direction,
    model_artifact_paths,
)
from trade_ai.logger import logger
from trade_ai.model.stock_metadata import METADATA_FEATURE_COLUMNS
from trade_ai.model.training.training_types import WalkForwardPlan_t
from trade_ai.model.training.trainingDataUtility.walkForwardPlanClass import (
    WalkForwardPlanCache,
)

from ...features import FEATURE_SCHEMA_VERSION, LGB_MODEL_INPUT_COLUMNS
from ..labeling import LABEL_SCHEMA_VERSION
from ..rl.oos_data import sha256_file, write_oos_predictions
from ..util import atomic_write_json
from .helper import (
    LightGBMTickerCacheMap,
    collect_lgb_partitions_from_cache,
    make_lgb_loader,
    preload_lgb_ticker_cache,
)
from .trainingStages.selection import select_n_validate


@dataclass(frozen=True)
class WalkForwardFoldResult:
    """Hold the compact outputs needed after one OOS fold finishes."""

    metadata: pd.DataFrame
    probabilities: np.ndarray


class LGB_TrainingClass:
    """Train one direction-specific LightGBM specialist and its forecast artifacts."""

    def __init__(self, direction: Direction = "long") -> None:
        """Bind the direction used for labels, artifacts, and OOS predictions."""
        # Keep one direction on the instance so every lifecycle stage uses the same contract.
        self.direction: Direction = direction

    def _train_walk_forward_fold(
        self,
        ticker_cache: LightGBMTickerCacheMap,
        plan: WalkForwardPlan_t,
        fold_index: int,
        fold_start: pd.Timestamp,
        fold_end: pd.Timestamp,
        selected_iterations: int,
        params: dict[str, object],
        categorical_features: list[str],
    ) -> WalkForwardFoldResult:
        """Fit one expanding-window model and return only its OOS output."""
        # Build the fold's fit and OOS data from the shared chronological boundaries.
        fold_parts = collect_lgb_partitions_from_cache(
            ticker_cache,
            self.direction,
            {
                "fit": (None, fold_start, True, False),
                "oos": (fold_start, fold_end, False, True),
            },
        )
        fold_train = fold_parts["fit"]
        fold_oos = fold_parts["oos"]

        # Fit a fresh model only on rows strictly before this fold's OOS window.
        fold_train_data = make_lgb_loader(fold_train, categorical_features)
        fold_model = lgb.train(
            params,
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
            "%s LightGBM walk-forward fold %d/%d: fit rows=%d OOS rows=%d "
            "OOS dates=%s..%s",
            self.direction,
            fold_index,
            len(plan.oos_folds),
            len(fold_train.features),
            len(fold_oos.features),
            fold_start.date(),
            (fold_end - pd.Timedelta(days=1)).date(),
        )
        return WalkForwardFoldResult(fold_metadata, fold_probabilities)

    def train(self) -> bool:
        """Train, validate, and save this direction's LightGBM model."""
        direction = self.direction
        # Resolve direction-specific output paths before fitting any model.
        model_path, schema_path = model_artifact_paths(direction, "lgb")
        if schema_path is None:
            raise RuntimeError("LightGBM training requires a schema sidecar path.")
        model_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Initializing %s LightGBM training pipeline.", direction)

        # DES-1 create WalkForwardPlan and prepare Data for selector training and validation stage
        plan = WalkForwardPlanCache.plan
        ticker_cache = preload_lgb_ticker_cache(direction)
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
        selector_train_data = make_lgb_loader(
            selector_train_partition,
            categorical_features,
        )
        selector_validation_data = make_lgb_loader(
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

        # DES-1 Selector & validation stage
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
        fold_metadata_parts: list[pd.DataFrame] = []
        fold_probability_parts: list[np.ndarray] = []
        for fold_index, (fold_start, fold_end) in enumerate(plan.oos_folds, start=1):
            # Keep fold-local datasets and the fitted Booster inside the helper scope.
            fold_result = self._train_walk_forward_fold(
                ticker_cache,
                plan,
                fold_index,
                fold_start,
                fold_end,
                selected_iterations,
                params,
                categorical_features,
            )
            fold_metadata_parts.append(fold_result.metadata)
            fold_probability_parts.append(fold_result.probabilities)

        # Refit with the selected iteration count, leaving the newest dates untouched.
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
        final_train_data = make_lgb_loader(final_train, categorical_features)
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
            pd.concat(fold_metadata_parts, ignore_index=True),
            np.concatenate(fold_probability_parts, axis=0),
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
