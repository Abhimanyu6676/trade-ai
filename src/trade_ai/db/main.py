from .firestore_collection_builder import (
    FirestoreCollection,
    FirestoreSingleton,
    advanceStageWrapper,
)
from .schema import (
    ActiveTrainingSessionSchema,
    MODEL_training_stage,
    ModelTrainingStatusSchema,
    TrainingSessionStatusSchema,
)

STAGE_ORDER: tuple[MODEL_training_stage, ...] = ("selection", "fold-fit", "final_fit")

DEFAULT_COLLECTION_NAME = "TRADE_AI_TRAINING"


# 3. Pre-configured repositories ready for import
training_session_status_db = FirestoreCollection(
    collection_name=DEFAULT_COLLECTION_NAME,
    schema=TrainingSessionStatusSchema,
    id_field="UNIQUE_VERSION",
)
model_training_status_db = advanceStageWrapper(
    collection_name=DEFAULT_COLLECTION_NAME,
    schema=ModelTrainingStatusSchema,
    id_field="MODEL_UNIQUE_VERSION",
    stage_field="model_training_stage",
    stage_order=STAGE_ORDER,
)
active_training_session_db = FirestoreSingleton(
    DEFAULT_COLLECTION_NAME, "ACTIVE_TRAINING_SESSION", ActiveTrainingSessionSchema
)
