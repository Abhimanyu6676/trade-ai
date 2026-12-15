from typing import Any

from trade_ai.logger import logger

from .main import active_training_session_db


class _trainingStateStore:
    state: Any = None
    status: Any = None

    def __init__(self):
        self.state = self._load_state()

    def _load_state(self):
        logger.info("")
        status = active_training_session_db.check_connection_and_state(
            "ACTIVE_TRAINING_SESSION"
        )
        logger.info(f"=================ACTIVE_TRAINING_SESSION status = {status}")

    def save_state(self):
        logger.info("")

    def getState(self):
        return self.state

    def save_file_atomically(self, local_path: str, drive_rel_path: str):
        logger.info("")


trainingStore = _trainingStateStore()
