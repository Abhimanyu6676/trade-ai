from trade_ai.config.trading_config import (
    SCHEMA_VERSION,
    Direction,
)
from trade_ai.db.firestore_collection_builder import advanceStageWrapper
from trade_ai.db.schema import (
    MODEL_family,
    MODEL_training_stage_order,
    ModelTrainingDataSchema,
    get_model_collection,
)
from trade_ai.logger import logger

from ...features import FEATURE_SCHEMA_VERSION
from ...modelTypes import PREDICTION_MODELS
from ..labeling import LABEL_SCHEMA_VERSION


def get_model_training_Schema(
    *,
    model_name: PREDICTION_MODELS,
    model_family: MODEL_family,
    direction: Direction,
    uniqueVersion: str,
) -> advanceStageWrapper[ModelTrainingDataSchema, str]:
    collection_name = get_model_collection(version=uniqueVersion)
    model_db = advanceStageWrapper(
        collection_name=collection_name,
        schema=ModelTrainingDataSchema,
        id_field="MODEL_UNIQUE_VERSION",
        stage_field="active_stage",
        stage_order=MODEL_training_stage_order,
    )
    model_db.get(
        doc_id=f"{uniqueVersion}_{model_name}",
        storeDoc=True,
    )
    if not model_db.data:
        logger.info(
            "No model_db data found, creating a fresh model_db before starting training"
        )
        model_db.create(
            data=ModelTrainingDataSchema(
                model_name=model_name,
                direction=direction,
                model_family=model_family,
                SCHEMA_VERSION=SCHEMA_VERSION,
                FEATURE_SCHEMA_VERSION=FEATURE_SCHEMA_VERSION,
                LABEL_SCHEMA_VERSION=LABEL_SCHEMA_VERSION,
                active_stage="selection",
            )
        )
    return model_db
