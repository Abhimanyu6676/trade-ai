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
from ..training_types import predictionProbabilities_t
from ..trainingDataUtility.walkForwardPlanClass import WalkForwardPlanCache
from .dataBuilder.lgb_cache_provide import (
    preload_lgb_ticker_cache,
)
from .trainingStages.final_fit import finalFitStageReturn_t, run_final_fit
from .trainingStages.selection import select_n_validate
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

        # region [c1] DES: prepare WalkForwardPlan, ticker_cache, model_params and other required data
        self.walkForwardPlan = WalkForwardPlanCache.plan
        self.ticker_cache = preload_lgb_ticker_cache(self.direction)

        # Preserve LightGBM's native categorical handling for market metadata.
        self.categorical_features: list[str] = list(METADATA_FEATURE_COLUMNS)

        # prepare model params
        self.model_params = {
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
        # endregion c1

        # region [c2] DES: verify which stage to run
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
        # TODO check if training status is in progress or finished, if finished, then check all stage data and artifacts and skip training

        stage = model_data.active_stage
        self.model_data = model_data
        logger.info(f"model training stage ************ {stage}")
        # endregion c2

        # region [c3] DES-1 Run Selector & validation stage
        self.run_selection_stage()

        # self.selection is set by `run_selection_stage` function, either by executing stage or from cloud data
        if self.selection is None:
            logger.error("Selector stage returned without data or invalid data")
            return False
        # endregion c3

        # DES-1 walk-forward OOS folds stage

        # Generate frozen, expanding-fold predictions for downstream PPO training.
        self.model_data, self.foldFitProbabilities = self.run_walk_forward_folds()

        # DES-1 Run Final Fit stage

        self.model_data, self.finalFitReturn = self.run_final_fit()

        # DES-1 Save OOS & Final Predictions

        if not self.foldFitProbabilities or not self.finalFitReturn:
            logger.error(
                "Training artifacts missing, cannot be saved, make sure you downloaded the artifacts properly from cloud"
            )
            return False

        self.save_oos_n_final_predictions(
            foldFitProbabilities=self.foldFitProbabilities,
            finalFitProbabilities=self.finalFitReturn.predictionsData,
        )

        # TODO mark training status as `FINISHED`
        if not self.model_data:
            logger.error(
                "Unexpected error at the end of final training, missing training data"
            )
            return False

        self.model_data.model_training_status = "FINISHED"
        self.model_data = model_training_data_db.save(self.model_data)

        return True

    def run_selection_stage(
        self,
    ):
        """Reuse a saved selector result or run and persist selection once."""
        if not self.model_data:
            logger.error("selection stage cannot proceed without model_data")
            return self.model_data
        # Saved selector data is the restart point for later LightGBM stages.
        if (
            self.model_data.active_stage != "selection"
            or self.model_data.lgb_selection_stage_data is not None
        ):
            logger.info(
                "Skipping LightGBM selection at stage %s; saved result present: %s",
                self.model_data.active_stage,
                self.model_data.lgb_selection_stage_data is not None,
            )
            if self.model_data.lgb_selection_stage_data:
                self.selection = self.model_data.lgb_selection_stage_data
            return self.model_data

        # Run selection only when this model record has no completed selector output.
        selection = select_n_validate(
            ticker_cache=self.ticker_cache,
            direction=self.direction,
            WalkForwardPlan=self.walkForwardPlan,
            categorical_features=self.categorical_features,
            model_params=self.model_params,
        )

        # Failed validation leaves the stage record untouched so selection can be retried.
        if selection is None:
            return None

        # Persist selector values before downstream folds consume them.
        self.selection = selection
        self.model_data.lgb_selection_stage_data = selection
        self.model_data = model_training_data_db.save(self.model_data)
        return

    def run_walk_forward_folds(
        self,
    ) -> tuple[
        ModelTrainingDataSchema | None,
        predictionProbabilities_t | None,
    ]:
        # Generate frozen, expanding-fold predictions for downstream PPO training.
        if not self.model_data:
            logger.error("fold_fit stage cannot proceed without model_data")
            return self.model_data, None
        if not self.selection:
            logger.error("fold_fit stage cannot proceed without selection_stage_data")
            return self.model_data, None
        if (
            self.model_data.active_stage != "fold-fit"
            or self.model_data.lgb_fold_fit_stage_data is not None
        ):
            logger.info(
                "Skipping LightGBM fold_fit at stage %s; saved result present: %s",
                self.model_data.active_stage,
                self.model_data.lgb_fold_fit_stage_data is not None,
            )
            # TODO download & return fold_fit OOS probabilities from cloud
            return self.model_data, None

        foldFitProbabilities = run_walk_forward_folds(
            ticker_cache=self.ticker_cache,
            direction=self.direction,
            WalkForwardPlan=self.walkForwardPlan,
            model_params=self.model_params,
            categorical_features=self.categorical_features,
            selected_iterations=self.selection.selected_iterations,
            save_predictions=False,
        )
        self.foldFitProbabilities = foldFitProbabilities

        return self.model_data, foldFitProbabilities

    def run_final_fit(
        self,
    ) -> tuple[
        ModelTrainingDataSchema | None,
        finalFitStageReturn_t | None,
    ]:
        if not self.model_data:
            logger.error("final_fit stage cannot proceed without model_data")
            return self.model_data, None
        if not self.selection:
            logger.error("final_fit stage cannot proceed without selection_stage_data")
            return self.model_data, None
        if (
            self.model_data.active_stage != "final_fit"
            or self.model_data.lgb_final_fit_stage_data is not None
        ):
            logger.info(
                "Skipping LightGBM fold_fit at stage %s; saved result present: %s",
                self.model_data.active_stage,
                self.model_data.lgb_fold_fit_stage_data is not None,
            )

            # TODO download & return final_fit OOS probabilities from cloud
            return self.model_data, None

        finalFitReturn = run_final_fit(
            ticker_cache=self.ticker_cache,
            WalkForwardPlan=self.walkForwardPlan,
            direction=self.direction,
            categorical_features=self.categorical_features,
            model_params=self.model_params,
            selected_iterations=self.selection.selected_iterations,
            selection=self.selection,
            save_predictions=False,
        )

        return self.model_data, finalFitReturn

    def save_oos_n_final_predictions(
        self,
        *,
        foldFitProbabilities: predictionProbabilities_t,
        finalFitProbabilities: predictionProbabilities_t,
    ):
        oos_prediction_path = write_oos_predictions(
            self.direction,
            "lgb",
            foldFitProbabilities.metadata,
            foldFitProbabilities.probabilities,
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
            finalFitProbabilities.metadata,
            finalFitProbabilities.probabilities,
            partition="final",
        )
        logger.info(
            "Saved %s LGB final prediction streams at path: %s",
            self.direction,
            final_prediction_path,
        )
