from copy import deepcopy

from trade_ai.logger import log_duration, logger

from .firestore_collection_builder import ConnectionStatus
from .main import active_training_version_db, training_session_data_db
from .schema import ActiveTrainingSessionVersionSchema, TrainingSessionDataSchema


class _trainingStateStore:
    _activeTrainingSessionVersion: ActiveTrainingSessionVersionSchema | None = None
    _activeTrainingSessionData: TrainingSessionDataSchema | None = None
    _status: ConnectionStatus = ConnectionStatus()

    def __init__(self):
        self._load_state()

    @log_duration("Load Store State")
    def _load_state(self):
        self._status = active_training_version_db.check_connection_and_state(
            "ACTIVE_TRAINING_SESSION"
        )
        logger.info(f"ACTIVE_TRAINING_SESSION status = {self._status}")

        if not self._status.state_loaded:
            logger.info("activeTrainingSessionVersion doesn't exists")
            return

        logger.info("activeTrainingSessionVersion exists, fetching doc")

        self._activeTrainingSessionVersion = active_training_version_db.get()
        logger.info(
            f"activeTrainingSessionVersion :: {self._activeTrainingSessionVersion}"
        )

        if self._status.state_loaded:
            self._status.state_loaded = True

        if not self._activeTrainingSessionVersion:
            logger.info("activeTrainingSessionVersion couldn't load")
            return

        logger.info("fetching activeTrainingSessionData doc")
        tempActiveTrainingSessionData = training_session_data_db.get(
            self._activeTrainingSessionVersion.ACTIVE_UNIQUE_VERSION
        )
        if tempActiveTrainingSessionData:
            self._activeTrainingSessionData = tempActiveTrainingSessionData
            logger.info(f"activeTrainingSessionData :: {tempActiveTrainingSessionData}")

    def createDefaultActiveTrainingVersion(
        self, ACTIVE_TRAINING_SESSION: str = "1_1_1"
    ) -> ActiveTrainingSessionVersionSchema | None:
        """Creates a default activeTrainingSession doc"""
        temp = active_training_version_db.create_once(
            ActiveTrainingSessionVersionSchema(
                ACTIVE_UNIQUE_VERSION=ACTIVE_TRAINING_SESSION
            )
        )
        if temp:
            self._activeTrainingSessionVersion = temp
            return temp
        return None

    def getActiveTrainingVersion(self) -> ActiveTrainingSessionVersionSchema | None:
        if self._activeTrainingSessionVersion:
            return deepcopy(self._activeTrainingSessionVersion)
        return None

    def createActiveTrainingData(
        self, data: TrainingSessionDataSchema
    ) -> TrainingSessionDataSchema | None:
        temp = training_session_data_db.create(data)
        if temp:
            self._activeTrainingSessionData = temp
            return temp
        return None

    def advanceActiveTrainingDataModelStage(
        self,
    ) -> TrainingSessionDataSchema | None:
        if self._activeTrainingSessionData:
            temp = training_session_data_db.advance_stage(
                doc_id=self._activeTrainingSessionData.UNIQUE_VERSION
            )
            if temp:
                self._activeTrainingSessionData = temp
                return temp
        return None

    def activeTrainingSessionData(self) -> TrainingSessionDataSchema | None:
        if self._activeTrainingSessionData:
            return deepcopy(self._activeTrainingSessionData)
        return None

    def status(self) -> ConnectionStatus:
        """Return a detached copy of the status."""
        return deepcopy(self._status)

    def save_state(self):
        logger.info("")

    def save_file_atomically(self, local_path: str, drive_rel_path: str):
        logger.info("")


trainingStore = _trainingStateStore()
