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
    LightGBMPartition,
    LightGBMTickerCacheMap,
    collect_lgb_partitions_from_cache,
    make_lgb_loader,
    preload_lgb_ticker_cache,
)


@dataclass(frozen=True)
class LightGBMSelectionResult:
    """Return only the selector values used by later training stages."""

    selected_iterations: int
    train_multi_logloss: float | None
    validation_multi_logloss: float
    class_prior_validation_multi_logloss: float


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

    def _select_training_iterations(
        self,
        selector_train_partition: LightGBMPartition,
        selector_validation_partition: LightGBMPartition,
        selector_train_data: lgb.Dataset,
        selector_validation_data: lgb.Dataset,
        params: dict[str, object],
    ) -> LightGBMSelectionResult | None:
        """Fit the validation selector and return only metrics needed downstream."""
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
            params,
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

        # DES-1 Selector & validation
        # Stop when the isolated selector fails its validation baseline gate.
        selection = self._select_training_iterations(
            selector_train_partition,
            selector_validation_partition,
            selector_train_data,
            selector_validation_data,
            params,
        )
        if selection is None:
            return False
        selected_iterations = selection.selected_iterations
        # Drop selector partitions before fold collection allocates its own large frames.
        del selector_train_partition, selector_validation_partition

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
