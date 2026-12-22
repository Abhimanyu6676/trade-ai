from dataclasses import dataclass

import torch

from trade_ai.config.trading_config import (
    SCHEMA_VERSION,
    Direction,
    model_artifact_paths,
)
from trade_ai.logger import logger
from trade_ai.model.models import GRUTradingBrain
from trade_ai.model.training.training_types import (
    WalkForwardPlan_t,
    predictionProbabilities_t,
)

from ....features import FEATURE_SCHEMA_VERSION
from ...labeling import LABEL_SCHEMA_VERSION
from ...rl.oos_data import merge_oos_predictions, write_oos_predictions
from ..dataBuilder.gru_cache_provider import collect_gru_partitions_from_cache
from ..dataBuilder.gru_data_loader import make_gru_DataLoader
from ..epoch_utils import fit_gru_fixed_epochs
from ..gru_data_types import GRUTickerCacheMap
from ..helper import atomic_torch_save, predict_gru_partition


@dataclass
class finalFitStageReturn_t:
    final_model: GRUTradingBrain
    predictionsData: predictionProbabilities_t


def run_final_fit(
    *,
    ticker_cache: GRUTickerCacheMap,
    WalkForwardPlan: WalkForwardPlan_t,
    torchDeviceType: torch.device,
    direction: Direction,
    sequence_length: int,
    batch_size: int,
    feature_cols: list[str],
    best_epoch: int,
    learning_rate: float,
    best_validation_loss: float,
    save_predictions: bool = True,
    save_model: bool = True,
) -> finalFitStageReturn_t:
    "Run Final-Fit stage, run final-fit, save modal, run prediction and save final OOS predictions"
    # DES: prepare data for Final Fit

    final_partitions = collect_gru_partitions_from_cache(
        ticker_cache,
        direction,
        sequence_length,
        {
            "fit": (None, WalkForwardPlan.final_holdout_start, True, False),
            "final": (WalkForwardPlan.final_holdout_start, None, False, True),
        },
    )

    final_fit_train_partition = final_partitions["fit"]

    final_fit_train_data = make_gru_DataLoader(
        final_fit_train_partition, batch_size, True, torchDeviceType
    )

    # DES: Refit with the selected iteration count, leaving the newest dates untouched.
    final_model = fit_gru_fixed_epochs(
        final_fit_train_data,
        len(feature_cols),
        best_epoch,
        learning_rate,
        torchDeviceType,
        seed=42 + len(WalkForwardPlan.oos_folds) + 1,
        stage="final-fit",
    )

    del (final_fit_train_partition, final_fit_train_data)

    # DES: Run prediction on final fit model

    final_metadata, final_probabilities = predict_gru_partition(
        final_model,
        final_partitions["final"],
        batch_size,
        torchDeviceType,
    )

    # DES: Persist final-holdout forecasts with their provenance

    final_metadata["fold_id"] = "final_holdout"
    final_metadata["model_training_cutoff"] = (
        WalkForwardPlan.final_holdout_start.date().isoformat()
    )

    if save_predictions:
        final_prediction_path = write_oos_predictions(
            direction=direction,
            family="gru",
            partition="final",
            mergedFrame=merge_oos_predictions(final_metadata, final_probabilities),
        )
        logger.info(
            "Saved %s GRU final-fit prediction streams at path: %s",
            direction,
            final_prediction_path,
        )

    # DES: Save model & schema mapping details

    if save_model:
        model_path, _ = model_artifact_paths(direction, "gru")
        model_path.parent.mkdir(parents=True, exist_ok=True)

        atomic_torch_save(
            {
                "trading_schema_version": SCHEMA_VERSION,
                "direction": direction,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "label_schema_version": LABEL_SCHEMA_VERSION,
                "feature_columns": feature_cols,
                "selection_best_epoch": best_epoch,
                "selection_validation_loss": best_validation_loss,
                "final_fit_sequences": sum(
                    len(dataset) for dataset, _ in final_partitions["fit"].values()
                ),
                "final_fit_cutoff": WalkForwardPlan.final_holdout_start.date().isoformat(),
                "walk_forward_folds": len(WalkForwardPlan.oos_folds),
                "state_dict": final_model.state_dict(),
            },
            model_path,
        )

        logger.info(
            "Saved refit %s GRU checkpoint through %s after selecting %d epochs: %s",
            direction,
            WalkForwardPlan.final_holdout_start.date(),
            best_epoch,
            model_path,
        )

    return finalFitStageReturn_t(
        final_model,
        predictionsData=predictionProbabilities_t(
            partition="final",
            metadata=final_metadata,
            probabilities=final_probabilities,
        ),
    )
