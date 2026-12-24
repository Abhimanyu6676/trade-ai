from trade_ai.config.trading_config import SCHEMA_VERSION
from trade_ai.logger import log_duration, logger
from trade_ai.model.features import FEATURE_SCHEMA_VERSION
from trade_ai.model.training.labeling import LABEL_SCHEMA_VERSION

from .firestore_collection_builder import (
    FirestoreSingleton,
    advanceStageWrapper,
)
from .schema import (
    ACTIVE_TRAINING_SCHEMA_DOC_ID,
    DEFAULT_COLLECTION_NAME,
    TRAINING_SESSION_VERSION_DATA_CLASS_TYPE,
    ActiveTrainingVersionSchema,
    SESSION_training_models_order,
    TrainingSessionDataSchema,
    generate_unique_version,
)


class _trainingStateStore:
    activeVersionDb: FirestoreSingleton[ActiveTrainingVersionSchema]
    activeSessionDb: advanceStageWrapper[TrainingSessionDataSchema, str]

    def __init__(self):
        self._load_state()

    @log_duration("Load Store State")
    def _load_state(self):
        # DES: prepare activeVersion Object and fetch data
        self.activeVersionDb = FirestoreSingleton(
            collection_name=DEFAULT_COLLECTION_NAME,
            fixed_doc_id=ACTIVE_TRAINING_SCHEMA_DOC_ID,
            schema=ActiveTrainingVersionSchema,
        )
        logger.info(
            f"activeVersionDB status : {self.activeVersionDb.status} data : {self.activeVersionDb.data}"
        )

        # DES: check if DB is connected
        if (
            self.activeVersionDb.status is None
            or not self.activeVersionDb.status.connected
        ):
            _tempErr = "Firestore DB is not connected, cannot proceed without DB"
            logger.error(_tempErr)
            raise RuntimeError(_tempErr)

        # DES: check if activeVersion state exists & loaded, else create new doc
        if (
            self.activeVersionDb.status is None
            or not self.activeVersionDb.status.state_loaded
        ):
            logger.warning(
                "activeVersionDB data doesn't exists, creating new default activeVersionSchema"
            )
            self.activeVersionDb.create(
                data=ActiveTrainingVersionSchema(ACTIVE_UNIQUE_VERSION="1_1_1")
            )
            logger.info(f"Created new activeVersion {self.activeVersionDb.data}")

        # DES: check if the activeVersion data exists & ACTIVE_UNIQUE_VERSION is present
        if self.activeVersionDb.data is None or not len(
            self.activeVersionDb.data.ACTIVE_UNIQUE_VERSION
        ):
            _tempErr = "activeVersion data couldn't be fetched/created, can't proceed"
            logger.error(_tempErr)
            raise RuntimeError(_tempErr)

        # DES: prepare activeSession Object and fetch data
        self.activeSessionDb = advanceStageWrapper(
            collection_name=DEFAULT_COLLECTION_NAME,
            schema=TrainingSessionDataSchema,
            id_field="UNIQUE_VERSION",
            stage_field="active_training_model",
            stage_order=SESSION_training_models_order,
        )
        self.activeSessionDb.get(
            doc_id=self.activeVersionDb.data.ACTIVE_UNIQUE_VERSION, storeDoc=True
        )
        logger.info(f"activeSession data {self.activeSessionDb.data}")


trainingStore = _trainingStateStore()


@log_duration("initiate & fetch Store")
def initiate_n_fetch_activeSession():
    logger.info("Initiating and fetching store")

    if not trainingStore.activeVersionDb.data:
        return

    currentTrainingSessionVersion = generate_unique_version(
        TRAINING_SESSION_VERSION_DATA_CLASS_TYPE(
            SCHEMA_VERSION=SCHEMA_VERSION,
            FEATURE_SCHEMA_VERSION=FEATURE_SCHEMA_VERSION,
            LABEL_SCHEMA_VERSION=LABEL_SCHEMA_VERSION,
        )
    )
    if (
        currentTrainingSessionVersion
        != trainingStore.activeVersionDb.data.ACTIVE_UNIQUE_VERSION
    ):
        logger.warning(
            "TrainingSessionVersion mismatch between active and current. checking if previous training finished"
        )
        activeVersionSession = trainingStore.activeSessionDb.get(
            doc_id=trainingStore.activeVersionDb.data.ACTIVE_UNIQUE_VERSION
        )
        if not activeVersionSession:
            _tempErr = "Couldn't fetch previous activeSession data, can't increment activeVersion. Either increment the activeVersion manually to force new version session or check previous session status"
            logger.error(_tempErr)
            raise RuntimeError(_tempErr)

        if activeVersionSession.training_session_status == "FINISHED":
            logger.info(
                "Previous session training was completed, incrementing the previous activeVersion"
            )
            # bump activeVersion & activeSessionDb.data to None so it can be created in next step
            trainingStore.activeVersionDb.update(
                partial_data={"ACTIVE_UNIQUE_VERSION": currentTrainingSessionVersion}
            )
            trainingStore.activeSessionDb.data = None
            logger.info(
                f"Updated activeVersion to {trainingStore.activeVersionDb.data.ACTIVE_UNIQUE_VERSION}"
            )
        else:
            # [ ] if previous training version was incomplete, check for --force_increment arg in command else show selector
            # [ ] also ensure that no version number has decremented in current code and only incremented by 1
            _tempErr = "Previous activeSession is incomplete, either complete that first or increment the activeVersion manually to force new version session"
            logger.error(_tempErr)
            raise RuntimeError(_tempErr)

    if not trainingStore.activeSessionDb.data:
        logger.warning(
            "activeSession data is missing and need to initialize the activeSession, creating new activeSession."
        )
        trainingStore.activeSessionDb.create(
            data=TrainingSessionDataSchema(
                SCHEMA_VERSION=SCHEMA_VERSION,
                FEATURE_SCHEMA_VERSION=FEATURE_SCHEMA_VERSION,
                LABEL_SCHEMA_VERSION=LABEL_SCHEMA_VERSION,
            )
        )
        logger.info(
            f"Created default activeSession for version {trainingStore.activeVersionDb.data.ACTIVE_UNIQUE_VERSION}"
        )
    if (
        not trainingStore.activeSessionDb.data
        or not trainingStore.activeSessionDb.data.UNIQUE_VERSION
    ):
        _tempErr = "Unable to create and fetch activeSession, cannot proceed."
        logger.error(_tempErr)
        raise RuntimeError(_tempErr)
