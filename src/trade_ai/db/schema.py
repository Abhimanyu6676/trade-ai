from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from trade_ai.config.trading_config import Direction

TRAINING_status = Literal["IN_PROGRESS", "FINISHED"]
SESSION_training_models = Literal[
    "long_lgb", "long_gru", "short_lgb", "short_gru", "ppo"
]


class TRAINING_SESSION_VERSION_DATA_CLASS_TYPE(BaseModel):
    SCHEMA_VERSION: int
    FEATURE_SCHEMA_VERSION: int
    LABEL_SCHEMA_VERSION: int


# DES-1 DB Schema


class ActiveTrainingSessionVersionSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ACTIVE_UNIQUE_VERSION: str


class TrainingSessionDataSchema(TRAINING_SESSION_VERSION_DATA_CLASS_TYPE):
    # Forbid unknown fields so stray keys never pollute Firestore
    model_config = ConfigDict(extra="forbid")

    # `${SCHEMA_VERSION}_${FEATURE_SCHEMA_VERSION}_${LABEL_SCHEMA_VERSION}`
    status: TRAINING_status
    UNIQUE_VERSION: str = ""
    session_training_stage: SESSION_training_models | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def build_unique_version(self) -> TrainingSessionDataSchema:
        self.UNIQUE_VERSION = f"{
            generate_unique_version(
                TRAINING_SESSION_VERSION_DATA_CLASS_TYPE(
                    SCHEMA_VERSION=self.SCHEMA_VERSION,
                    FEATURE_SCHEMA_VERSION=self.FEATURE_SCHEMA_VERSION,
                    LABEL_SCHEMA_VERSION=self.LABEL_SCHEMA_VERSION,
                )
            )
        }"
        return self


MODEL_family = Literal["gru", "lgb", "ppo"]
MODEL_training_stage = Literal["selection", "fold-fit", "final_fit"]


class ModelTrainingDataSchema(TRAINING_SESSION_VERSION_DATA_CLASS_TYPE):
    model_config = ConfigDict(extra="forbid")

    direction: Direction
    model_family: MODEL_family
    # `${SCHEMA_VERSION}_${FEATURE_SCHEMA_VERSION}_${LABEL_SCHEMA_VERSION}_${direction}_${model_family}`
    MODEL_UNIQUE_VERSION: str = ""
    model_training_stage: MODEL_training_stage
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def build_unique_version(self) -> ModelTrainingDataSchema:
        self.MODEL_UNIQUE_VERSION = f"{
            generate_unique_version(
                TRAINING_SESSION_VERSION_DATA_CLASS_TYPE(
                    SCHEMA_VERSION=self.SCHEMA_VERSION,
                    FEATURE_SCHEMA_VERSION=self.FEATURE_SCHEMA_VERSION,
                    LABEL_SCHEMA_VERSION=self.LABEL_SCHEMA_VERSION,
                )
            )
        }_{self.direction}_{self.model_family}"
        return self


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
