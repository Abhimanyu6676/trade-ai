from typing import Any

from trade_ai.config.trading_config import (
    SCHEMA_VERSION,
    Direction,
)
from trade_ai.db.main import model_training_data_db
from trade_ai.db.schema import ModelTrainingDataSchema
from trade_ai.logger import logger
from trade_ai.model.stock_metadata import METADATA_FEATURE_COLUMNS

from ...features import FEATURE_SCHEMA_VERSION
from ..labeling import LABEL_SCHEMA_VERSION
from ..rl.oos_data import write_oos_predictions
from ..training_types import WalkForwardPlan_t, predictionProbabilities_t
from ..trainingDataUtility.walkForwardPlanClass import WalkForwardPlanCache
from .dataBuilder.lgb_cache_provide import (
    LightGBMTickerCacheMap,
    preload_lgb_ticker_cache,
)
from .trainingStages.final_fit import finalFitStageReturn_t, run_final_fit
from .trainingStages.selection import LightGBMSelectionResult, select_n_validate
from .trainingStages.walk_forward_folds import run_walk_forward_folds


class LGB_TrainingClass:
    """Train one direction-specific LightGBM specialist and its forecast artifacts."""

    def __init__(self, direction: Direction = "long") -> None:
        """Bind the direction used for labels, artifacts, and OOS predictions."""
        # Keep one direction on the instance so every lifecycle stage uses the same contract.
        self.direction: Direction = direction

    def train(self, *, model_data: ModelTrainingDataSchema | None = None) -> bool:
        """Train, validate, and save this direction's LightGBM model."""

        logger.info("Initializing %s LightGBM training pipeline.", self.direction)
        logger.info(f"model_data --, {model_data}")

        # DES: prepare WalkForwardPlan, ticker_cache, model_params and other required data
        plan = WalkForwardPlanCache.plan
        ticker_cache = preload_lgb_ticker_cache(self.direction)

        # Preserve LightGBM's native categorical handling for market metadata.
        categorical_features: list[str] = list(METADATA_FEATURE_COLUMNS)

        # prepare model params
        model_params = {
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
        # DES-1 verify which stage to run

        if not model_data:
            logger.info(
                "No model_data found, creating a fresh model_data before starting training"
            )
            model_data = model_training_data_db.create(
                ModelTrainingDataSchema(
                    model_name="long_lgb" if self.direction == "long" else "short_lgb",
                    direction=self.direction,
                    model_family="lgb",
                    SCHEMA_VERSION=SCHEMA_VERSION,
                    FEATURE_SCHEMA_VERSION=FEATURE_SCHEMA_VERSION,
                    LABEL_SCHEMA_VERSION=LABEL_SCHEMA_VERSION,
                    active_stage="selection",
                )
            )

        if not model_data:
            logger.error(
                "Cannot proceed without model_data. create a fresh model_data before starting training"
            )
            return False

        stage = model_data.active_stage
        logger.info(f"model training stage ************ {stage}")

        # DES-1 Run Selector & validation stage

        selection = self.run_selection_stage(
            ticker_cache=ticker_cache,
            direction=self.direction,
            WalkForwardPlan=plan,
            categorical_features=categorical_features,
            model_params=model_params,
        )
        if selection is None:
            return False

        # DES-1 walk-forward OOS folds stage

        # Generate frozen, expanding-fold predictions for downstream PPO training.
        oosProbabilities = self.run_walk_forward_folds(
            ticker_cache=ticker_cache,
            direction=self.direction,
            WalkForwardPlan=plan,
            selected_iterations=selection.selected_iterations,
            model_params=model_params,
            categorical_features=categorical_features,
        )

        # DES-1 Run Final Fit stage

        finalFitReturn = self.run_final_fit(
            ticker_cache=ticker_cache,
            WalkForwardPlan=plan,
            direction=self.direction,
            categorical_features=categorical_features,
            model_params=model_params,
            selected_iterations=selection.selected_iterations,
            selection=selection,
        )

        # DES-1 Save OOS & Final Predictions

        self.save_oos_n_final_predictions(
            oosProbabilities=oosProbabilities, finalFitReturn=finalFitReturn
        )

        return True

    def run_selection_stage(
        self,
        *,
        ticker_cache: LightGBMTickerCacheMap,
        direction: Direction,
        WalkForwardPlan: WalkForwardPlan_t,
        categorical_features: list[str],
        model_params: dict[str, Any],
    ) -> LightGBMSelectionResult | None:
        selection = select_n_validate(
            ticker_cache=ticker_cache,
            direction=direction,
            WalkForwardPlan=WalkForwardPlan,
            categorical_features=categorical_features,
            model_params=model_params,
        )

        return selection

    def run_walk_forward_folds(
        self,
        *,
        ticker_cache: LightGBMTickerCacheMap,
        direction: Direction,
        WalkForwardPlan: WalkForwardPlan_t,
        selected_iterations: int,
        categorical_features: list[str],
        model_params: dict[str, Any],
    ) -> predictionProbabilities_t:
        # Generate frozen, expanding-fold predictions for downstream PPO training.
        return run_walk_forward_folds(
            ticker_cache=ticker_cache,
            direction=direction,
            WalkForwardPlan=WalkForwardPlan,
            selected_iterations=selected_iterations,
            model_params=model_params,
            categorical_features=categorical_features,
            save_predictions=False,
        )

    def run_final_fit(
        self,
        *,
        ticker_cache: LightGBMTickerCacheMap,
        direction: Direction,
        WalkForwardPlan: WalkForwardPlan_t,
        selected_iterations: int,
        categorical_features: list[str],
        selection: LightGBMSelectionResult,
        model_params: dict[str, Any],
    ):
        return run_final_fit(
            ticker_cache=ticker_cache,
            WalkForwardPlan=WalkForwardPlan,
            direction=direction,
            categorical_features=categorical_features,
            model_params=model_params,
            selected_iterations=selected_iterations,
            selection=selection,
            save_predictions=False,
        )

    def save_oos_n_final_predictions(
        self,
        *,
        oosProbabilities: predictionProbabilities_t,
        finalFitReturn: finalFitStageReturn_t,
    ):
        oos_prediction_path = write_oos_predictions(
            self.direction,
            "lgb",
            oosProbabilities.metadata,
            oosProbabilities.probabilities,
            partition="oos",
        )
        logger.info(
            "Saved %s LGB oos prediction streams at path: %s",
            self.direction,
            oos_prediction_path,
        )

        final_prediction_path = write_oos_predictions(
            self.direction,
            "lgb",
            finalFitReturn.predictionsData.metadata,
            finalFitReturn.predictionsData.probabilities,
            partition="final",
        )
        logger.info(
            "Saved %s LGB final prediction streams at path: %s",
            self.direction,
            final_prediction_path,
        )
