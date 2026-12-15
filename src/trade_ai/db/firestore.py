import os
from pathlib import Path

from google.cloud import firestore

FIRESTORE_KEY_PATH = Path(__file__).resolve().parent / "firestore-key.json"


def _init_firestore_client() -> firestore.Client:
    cred_path = Path(
        os.getenv("GOOGLE_APPLICATION_CREDENTIALS", FIRESTORE_KEY_PATH)
    ).resolve()
    if not cred_path:
        raise OSError(
            "GOOGLE_APPLICATION_CREDENTIALS is not set. "
            "Set it in your .env file or environment variables."
        )
    if not Path(cred_path).is_file():
        raise FileNotFoundError(f"Service account key not found at: {cred_path}")
    return firestore.Client(
        # project="winter-environs-302406", # not needed when using json key
        # database="trade-ai-db", # omit database name, google use default db by default, to stay within free tier limit
    )


# 2. Initialize single shared client
db = _init_firestore_client()
