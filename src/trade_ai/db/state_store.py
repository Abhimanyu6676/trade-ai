from copy import deepcopy

from trade_ai.logger import log_duration, logger

from .firestore_collection_builder import ConnectionStatus
from .main import active_training_version_db, training_session_data_db
from .schema import ActiveTrainingSessionVersionSchema, TrainingSessionDataSchema


class _trainingStateStore:
    _activeTrainingSessionVersion: ActiveTrainingSessionVersionSchema | None = None
    _activeTrainingSessionVersion_status: ConnectionStatus = ConnectionStatus()
    _activeTrainingSessionData: TrainingSessionDataSchema | None = None
    _activeTrainingSessionData_status: bool = False

    def __init__(self):
        self._load_state()

    def _load_active_training_version(self):
        self._activeTrainingSessionVersion_status = (
            active_training_version_db.check_connection_and_state(
                "ACTIVE_TRAINING_SESSION"
            )
        )
        logger.info(
            f"ACTIVE_TRAINING_SESSION DB status = {self._activeTrainingSessionVersion_status}"
        )

        if not self._activeTrainingSessionVersion_status.connected:
            logger.error("Firestore DB is not connected, cannot proceed without DB")
            raise RuntimeError(
                "Firestore DB is not connected, cannot proceed without DB"
            )

        if not self._activeTrainingSessionVersion_status.state_loaded:
            logger.info("activeTrainingSessionVersion doesn't exists")
            return

        self._activeTrainingSessionVersion = active_training_version_db.get()

        if not self._activeTrainingSessionVersion:
            logger.error("activeTrainingSessionVersion exists but couldn't load")
            raise RuntimeError("activeTrainingSessionVersion exists but couldn't load")

        logger.info(
            f"activeTrainingSessionVersion :: {self._activeTrainingSessionVersion}"
        )

        if not self._activeTrainingSessionVersion_status.state_loaded:
            self._activeTrainingSessionVersion_status.state_loaded = True

    def load_active_training_data(self):
        logger.info("loading activeTrainingSessionData doc")

        if not self._activeTrainingSessionVersion:
            return

        tempActiveTrainingSessionData = training_session_data_db.get(
            self._activeTrainingSessionVersion.ACTIVE_UNIQUE_VERSION
        )

        if tempActiveTrainingSessionData:
            self._activeTrainingSessionData = tempActiveTrainingSessionData
            self._activeTrainingSessionData_status = True
            logger.info(f"activeTrainingSessionData :: {tempActiveTrainingSessionData}")

    @log_duration("Load Store State")
    def _load_state(self):
        self._load_active_training_version()

        self.load_active_training_data()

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
            if not self._activeTrainingSessionVersion_status.state_loaded:
                self._activeTrainingSessionVersion_status.state_loaded = True
            return deepcopy(temp)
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
            self._activeTrainingSessionData_status = True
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
        return deepcopy(self._activeTrainingSessionVersion_status)

    def save_state(self):
        logger.info("")

    def save_file_atomically(self, local_path: str, drive_rel_path: str):
        logger.info("")


trainingStore = _trainingStateStore()
