from trade_ai.config.trading_config import (
    Direction,
)
from trade_ai.logger import logger
from trade_ai.model.stock_metadata import METADATA_FEATURE_COLUMNS

from ..rl.oos_data import write_oos_predictions
from ..trainingDataUtility.walkForwardPlanClass import WalkForwardPlanCache
from .dataBuilder.lgb_cache_provide import (
    preload_lgb_ticker_cache,
)
from .trainingStages.final_fit import run_final_fit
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

        logger.info("Initializing %s LightGBM training pipeline.", self.direction)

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

        # DES-1 Run Selector & validation stage

        selection = select_n_validate(
            ticker_cache=ticker_cache,
            direction=self.direction,
            WalkForwardPlan=plan,
            categorical_features=categorical_features,
            model_params=model_params,
        )
        if selection is None:
            return False
        selected_iterations = selection.selected_iterations

        # DES-1 walk-forward OOS folds stage

        # Generate frozen, expanding-fold predictions for downstream PPO training.
        oosProbabilities = run_walk_forward_folds(
            ticker_cache=ticker_cache,
            direction=self.direction,
            WalkForwardPlan=plan,
            selected_iterations=selected_iterations,
            model_params=model_params,
            categorical_features=categorical_features,
            save_predictions=False,
        )

        # DES-1 Run Final Fit stage

        finalFitReturn = run_final_fit(
            ticker_cache=ticker_cache,
            WalkForwardPlan=plan,
            direction=self.direction,
            categorical_features=categorical_features,
            model_params=model_params,
            selected_iterations=selected_iterations,
            selection=selection,
            save_predictions=False,
        )

        # DES-1 Save OOS & Final Predictions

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

        return True
