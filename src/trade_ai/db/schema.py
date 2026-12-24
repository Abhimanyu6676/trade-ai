from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from trade_ai.config.trading_config import Direction
from trade_ai.model.training.rl.oos_data import PredictionPartition
from trade_ai.model.training.train_lgb.lgb_data_types import LightGBMSelectionResult

from ..model.modelTypes import PREDICTION_MODELS

DEFAULT_COLLECTION_NAME = "TRADE_AI_TRAINING"


class TRAINING_SESSION_VERSION_DATA_CLASS_TYPE(BaseModel):
    SCHEMA_VERSION: int
    FEATURE_SCHEMA_VERSION: int
    LABEL_SCHEMA_VERSION: int


TRAINING_status = Literal["IN_PROGRESS", "FINISHED"]
ACTIVE_TRAINING_SCHEMA_DOC_ID = "ACTIVE_TRAINING_VERSION"

MODEL_family = Literal["gru", "lgb", "ppo"]
MODEL_training_stage = Literal["selection", "fold-fit", "final-fit"]
MODEL_training_stage_order: tuple[MODEL_training_stage, ...] = (
    "selection",
    "fold-fit",
    "final-fit",
)
SESSION_training_models_order: tuple[PREDICTION_MODELS, ...] = (
    "long_lgb",
    "long_gru",
    "short_lgb",
    "short_gru",
    "meta_ensemble",
)


# DES-1 DB Schema


class ActiveTrainingVersionSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ACTIVE_UNIQUE_VERSION: str


class model_file_N_probabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")

    partition: PredictionPartition
    merged_probabilities_uri: str
    model_uri: str | None = None


class ModelTrainingDataSchema(TRAINING_SESSION_VERSION_DATA_CLASS_TYPE):
    model_config = ConfigDict(extra="forbid")

    model_name: PREDICTION_MODELS
    direction: Direction
    model_family: MODEL_family
    MODEL_UNIQUE_VERSION: str = ""  # `${SCHEMA_VERSION}_${FEATURE_SCHEMA_VERSION}_${LABEL_SCHEMA_VERSION}_${model_name}`
    active_stage: MODEL_training_stage
    model_training_status: TRAINING_status = "IN_PROGRESS"
    # Cache the selector's validated output in this model's Firestore document.
    lgb_selection_stage_data: LightGBMSelectionResult | None = None
    lgb_fold_fit_stage_data: model_file_N_probabilities | None = None
    lgb_final_fit_stage_data: model_file_N_probabilities | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def build_unique_version(self) -> ModelTrainingDataSchema:
        base = generate_unique_version(self)
        self.MODEL_UNIQUE_VERSION = f"{base}_{self.model_name}"
        return self


class TrainingSessionDataSchema(TRAINING_SESSION_VERSION_DATA_CLASS_TYPE):
    # Forbid unknown fields so stray keys never pollute Firestore
    model_config = ConfigDict(extra="forbid")

    # `${SCHEMA_VERSION}_${FEATURE_SCHEMA_VERSION}_${LABEL_SCHEMA_VERSION}`
    UNIQUE_VERSION: str = ""
    active_training_model: PREDICTION_MODELS | None = None
    training_session_status: TRAINING_status = "IN_PROGRESS"
    models_trained: set[PREDICTION_MODELS] = set()
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    # Held in Python memory only; excluded when dumping the parent doc to Firestore
    model_data: dict[PREDICTION_MODELS, ModelTrainingDataSchema] = Field(
        default_factory=dict, exclude=True
    )

    @model_validator(mode="after")
    def build_unique_version(self) -> TrainingSessionDataSchema:
        self.UNIQUE_VERSION = generate_unique_version(self)
        return self


def get_model_collection(*, version: str):
    return f"{DEFAULT_COLLECTION_NAME}/{version}/models"


def generate_unique_version(
    TRAINING_SESSION_VERSION_CATALOG: TRAINING_SESSION_VERSION_DATA_CLASS_TYPE,
) -> str:
    return f"{TRAINING_SESSION_VERSION_CATALOG.SCHEMA_VERSION}_{TRAINING_SESSION_VERSION_CATALOG.FEATURE_SCHEMA_VERSION}_{TRAINING_SESSION_VERSION_CATALOG.LABEL_SCHEMA_VERSION}"


def parse_unique_version(
    unique_version: str,
) -> TRAINING_SESSION_VERSION_DATA_CLASS_TYPE:
    parts = unique_version.split("_")
    if len(parts) != 3:
        raise ValueError(
            f"Expected 3 underscore-separated parts, got {len(parts)}: {unique_version!r}"
        )
    schema_v, feature_v, label_v = parts
    return TRAINING_SESSION_VERSION_DATA_CLASS_TYPE(
        SCHEMA_VERSION=int(schema_v),
        FEATURE_SCHEMA_VERSION=int(feature_v),
        LABEL_SCHEMA_VERSION=int(label_v),
    )
