from trade_ai.config.trading_config import SCHEMA_VERSION
from trade_ai.logger import log_duration, logger
from trade_ai.model.features import FEATURE_SCHEMA_VERSION
from trade_ai.model.training.labeling import LABEL_SCHEMA_VERSION

from .schema import (
    TRAINING_SESSION_VERSION_DATA_CLASS_TYPE,
    ActiveTrainingSessionVersionSchema,
    TrainingSessionDataSchema,
    generate_unique_version,
)
from .state_store import trainingStore as store


@log_duration("initiate & fetch Store")
def initiate_n_fetch_store() -> tuple[
    ActiveTrainingSessionVersionSchema | None, TrainingSessionDataSchema | None
]:
    store_status = store.status()
    if not store_status.state_loaded:
        logger.error(
            "Store ACTIVE_TRAINING_SESSION doesn't exist, Default doc will be created with '1_1_1'"
        )
        store.createDefaultActiveTrainingVersion()
        logger.info(
            f"created ACTIVE_TRAINING_SESSION doc: {store.getActiveTrainingVersion()}"
        )
    # compare activeTrainingSessionVersion with current version
    activeTrainingSessionVersion = store.getActiveTrainingVersion()
    if not activeTrainingSessionVersion:
        logger.error(
            f"activeTrainingSessionVersion is invalid {activeTrainingSessionVersion}"
        )
        return None, None
    logger.info(
        f"activeTrainingSessionVersion = {activeTrainingSessionVersion.ACTIVE_UNIQUE_VERSION}"
    )
    currentTrainingSessionVersion = generate_unique_version(
        TRAINING_SESSION_VERSION_DATA_CLASS_TYPE(
            SCHEMA_VERSION=SCHEMA_VERSION,
            FEATURE_SCHEMA_VERSION=FEATURE_SCHEMA_VERSION,
            LABEL_SCHEMA_VERSION=LABEL_SCHEMA_VERSION,
        )
    )
    logger.info(f"currentTrainingSessionVersion = {currentTrainingSessionVersion}")
    if (
        currentTrainingSessionVersion
        != activeTrainingSessionVersion.ACTIVE_UNIQUE_VERSION
    ):
        # TODO check if new training version is incremented, if yes, then check if previous training was complete,
        # if previous training was complete, then create new training data with new version
        # if previous training version was incomplete, check for --force_increment arg in command else show selector
        # if force training is present then increment
        # also ensure that no version number has decremented in current code and only incremented by 1
        logger.error(
            "TrainingSessionVersion mismatch between active and current, version can only be incremented and not vice-versa. either update the version in DB manually or update local repo version numbers to proceed"
        )
        return activeTrainingSessionVersion, None
    logger.info(
        f"Proceeding with TRAINING_SESSION_VERSION {currentTrainingSessionVersion}"
    )

    if not store._activeTrainingSessionData_status:
        logger.info("activeTrainingSessionData isn't loaded, attempting to fetch doc")
        store.load_active_training_data()

    activeTrainingSessionData = store.activeTrainingSessionData()
    logger.info(f"activeTrainingSessionData :: {activeTrainingSessionData}")

    if not activeTrainingSessionData:
        logger.info(
            f"No activeTrainingSessionData found for VERSION {activeTrainingSessionVersion.ACTIVE_UNIQUE_VERSION}. Starting fresh"
        )
        activeTrainingSessionData = store.createActiveTrainingData(
            TrainingSessionDataSchema(
                SCHEMA_VERSION=SCHEMA_VERSION,
                FEATURE_SCHEMA_VERSION=FEATURE_SCHEMA_VERSION,
                LABEL_SCHEMA_VERSION=LABEL_SCHEMA_VERSION,
            )
        )
        logger.info(
            f"Created fresh activeTrainingSessionData : {activeTrainingSessionVersion}"
        )
    if not activeTrainingSessionData:
        logger.error(
            "error while creating activeTrainingSessionData, can't proceed without it"
        )
        return activeTrainingSessionVersion, None

    return activeTrainingSessionVersion, activeTrainingSessionData
