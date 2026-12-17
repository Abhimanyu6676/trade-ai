import os
from pathlib import Path

from google.cloud import firestore, storage

KEY_PATH = Path(__file__).resolve().parent / "firestore-key.json"
BUCKET_NAME = "trade-ai-bucket"


def _configure_credentials() -> None:
    cred_path = Path(os.getenv("GOOGLE_APPLICATION_CREDENTIALS", KEY_PATH)).resolve()
    if not cred_path.is_file():
        raise FileNotFoundError(f"Service account key not found at: {cred_path}")

    # Sets it for firestore.Client(), storage.Client(), and pandas/gcsfs
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(cred_path)


def _init_firestore_client() -> firestore.Client:
    return firestore.Client(
        # project="winter-environs-302406", # not needed when using json key
        # database="trade-ai-db", # omit database name, google use default db by default, to stay within free tier limit
    )


def _init_storage_client() -> storage.Client:
    return storage.Client(
        # project="winter-environs-302406", # automatically read from json key
    )


# 1. Configure credentials once
_configure_credentials()

# 2. Initialize single shared clients
db = _init_firestore_client()
storage_client = _init_storage_client()
bucket = storage_client.bucket(BUCKET_NAME)
