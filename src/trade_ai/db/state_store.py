from copy import deepcopy

from trade_ai.logger import logger

from .firestore_collection_builder import ConnectionStatus
from .main import ActiveTrainingSessionSchema, active_training_session_db


class _trainingStateStore:
    _activeTrainingSessionVersion: ActiveTrainingSessionSchema | None = None
    _status: ConnectionStatus = ConnectionStatus()

    def __init__(self):
        self._load_state()

    def _load_state(self):
        logger.info("")
        self._status = active_training_session_db.check_connection_and_state(
            "ACTIVE_TRAINING_SESSION"
        )
        logger.info(f"=================ACTIVE_TRAINING_SESSION status = {self._status}")

        if self._status.state_loaded:
            logger.info("CurrentTrainingSessionVersion exists")

            self._activeTrainingSessionVersion = active_training_session_db.get()
            if self._status.state_loaded:
                self._status.state_loaded = True

            return

        logger.info("CurrentTrainingSessionVersion doesn't exists")

    def save_state(self):
        logger.info("")

    def activeTrainingSessionVersion(self):
        """Return a detached copy of the current training session state."""
        # Copy nested state too, so callers cannot mutate the store through the returned value.
        return deepcopy(self._activeTrainingSessionVersion)

    def createDefaultActiveTrainingSessionVersion(
        self, ACTIVE_TRAINING_SESSION: str = "1_1_1"
    ):
        """Creates a default activeTrainingSession doc"""
        self._activeTrainingSessionVersion = active_training_session_db.create_once(
            ActiveTrainingSessionSchema(ACTIVE_UNIQUE_VERSION=ACTIVE_TRAINING_SESSION)
        )

    def status(self):
        """Return a detached copy of the status."""
        # Copy nested state too, so callers cannot mutate the store through the returned value.
        return deepcopy(self._status)

    def save_file_atomically(self, local_path: str, drive_rel_path: str):
        logger.info("")


trainingStore = _trainingStateStore()
