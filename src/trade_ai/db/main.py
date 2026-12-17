from .firestore_collection_builder import (
    FirestoreSingleton,
    advanceStageWrapper,
)
from .schema import (
    ActiveTrainingSessionVersionSchema,
    MODEL_training_stage,
    ModelTrainingDataSchema,
    SESSION_training_models,
    TrainingSessionDataSchema,
)

STAGE_ORDER: tuple[MODEL_training_stage, ...] = ("selection", "fold-fit", "final_fit")
SESSION_training_models_order: tuple[SESSION_training_models, ...] = (
    "long_lgb",
    "long_gru",
    "short_lgb",
    "short_gru",
    "ppo",
)

DEFAULT_COLLECTION_NAME = "TRADE_AI_TRAINING"


# 3. Pre-configured repositories ready for import
active_training_version_db = FirestoreSingleton(
    DEFAULT_COLLECTION_NAME,
    "ACTIVE_TRAINING_SESSION",
    ActiveTrainingSessionVersionSchema,
)
training_session_data_db = advanceStageWrapper(
    collection_name=DEFAULT_COLLECTION_NAME,
    schema=TrainingSessionDataSchema,
    id_field="UNIQUE_VERSION",
    stage_field="session_training_stage",
    stage_order=SESSION_training_models_order,
)
model_training_data_db = advanceStageWrapper(
    collection_name=DEFAULT_COLLECTION_NAME,
    schema=ModelTrainingDataSchema,
    id_field="MODEL_UNIQUE_VERSION",
    stage_field="model_training_stage",
    stage_order=STAGE_ORDER,
)
