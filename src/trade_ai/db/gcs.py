import io
import json
import pickle
import tempfile
from pathlib import Path
from typing import Any

import lightgbm as lgb
import pandas as pd
import torch
from google.api_core.exceptions import Conflict, NotFound
from google.cloud.storage import Bucket

from trade_ai.logger import logger

from .firestore import bucket  # Adjust import path to match your module name

GCS_UPLOAD_CHUNK_SIZE = 5 * 1024 * 1024


class GCSStorageManager:
    """Helper class for saving/fetching GRU, LightGBM, PPO, CSV, and JSON files in GCS."""

    def __init__(self, bucket: Bucket):
        self.bucket = bucket
        self._bucket_prefix = f"gs://{self.bucket.name}/"
        bucket.storage_class = "STANDARD"
        bucket.iam_configuration.uniform_bucket_level_access_enabled = True
        bucket.iam_configuration.public_access_prevention = "enforced"
        bucket.soft_delete_policy.retention_duration_seconds = 0  # Disable Soft Delete

        try:
            self.bucket.create(location="asia-south1")
            logger.info(
                f"Created gs://{self.bucket.name} in {self.bucket.location} "
                f"(soft delete: {self.bucket.soft_delete_policy.retention_duration_seconds}s)"
            )

        except Conflict:
            logger.info(
                f"Bucket gs://{self.bucket.name} already exists (or name is taken globally)."
            )
            if self.bucket.soft_delete_policy.retention_duration_seconds != 0:
                self.bucket.soft_delete_policy.retention_duration_seconds = 0
                self.bucket.patch()
                logger.info(
                    f"Disabled soft delete on existing bucket gs://{self.bucket.name}."
                )

    def _normalize_path(self, path_or_uri: str) -> str:
        """Return a bucket-relative object name from a path or GCS URI.

        For a manager configured with bucket ``trade-ai-bucket``,
        ``gs://trade-ai-bucket/models/long_lgb/v1/model.txt`` becomes
        ``models/long_lgb/v1/model.txt``. A leading slash is also removed from
        relative paths. URIs naming another bucket are rejected.
        """
        # Strip this manager's URI prefix so GCS receives only the object name.
        if path_or_uri.startswith(self._bucket_prefix):
            return path_or_uri[len(self._bucket_prefix) :].lstrip("/")

        # Reject foreign GCS URIs instead of accidentally treating them as object names.
        if path_or_uri.startswith("gs://"):
            raise ValueError(
                f"URI '{path_or_uri}' does not belong to bucket '{self.bucket.name}'"
            )

        # Normalize leading slashes for callers that supply a bucket-relative path.
        return path_or_uri.lstrip("/")

    def _to_uri(self, path_or_uri: str) -> str:
        """Return this bucket's canonical ``gs://`` URI for a path or same-bucket URI.

        With bucket ``trade-ai-bucket``, either
        ``models/long_lgb/v1/model.txt`` or
        ``gs://trade-ai-bucket/models/long_lgb/v1/model.txt`` returns
        ``gs://trade-ai-bucket/models/long_lgb/v1/model.txt``.
        """
        # Normalize first to prevent duplicate bucket prefixes and validate URI ownership.
        clean_path = self._normalize_path(path_or_uri)
        return f"{self._bucket_prefix}{clean_path}"

    def _upload_local_file(
        self, local_path: str | Path, blob_path: str, content_type: str
    ) -> str:
        path = Path(local_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found at: {path}")

        clean_path = self._normalize_path(blob_path)
        blob = self.bucket.blob(clean_path)
        # Use resumable chunks for large local checkpoints and CSV files.
        blob.chunk_size = GCS_UPLOAD_CHUNK_SIZE
        blob.upload_from_filename(str(path), content_type=content_type)
        return self._to_uri(clean_path)

    # --- GRU / PyTorch Models (.pt / .pth) ---
    def save_model(
        self,
        model_or_path: torch.nn.Module | str | Path,
        blob_path: str,
        config: dict[str, Any] | None = None,
    ) -> str:
        """Upload a PyTorch model or file through the shared checkpoint serializer."""
        # Reuse the mid-training method so model payload formats stay consistent.
        return self.save_model_mid_training(model_or_path, blob_path, config=config)

    def save_model_mid_training(
        self,
        model_or_path: torch.nn.Module | str | Path,
        blob_path: str,
        config: dict[str, Any] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        epoch: int | None = None,
        extra_state: dict[str, Any] | None = None,
    ) -> str:
        """Upload model and resume metadata without allowing reserved-key collisions."""
        if isinstance(model_or_path, (str, Path)):
            return self._upload_local_file(
                model_or_path, blob_path, "application/octet-stream"
            )

        if isinstance(model_or_path, torch.nn.Module):
            clean_path = self._normalize_path(blob_path)
            has_metadata = any(
                x is not None for x in (config, optimizer, epoch, extra_state)
            )

            if has_metadata:
                # Keep checkpoint structure fields owned by this method from being replaced.
                reserved_keys = {
                    "state_dict",
                    "config",
                    "optimizer_state_dict",
                    "epoch",
                }
                conflicting_keys = reserved_keys.intersection(extra_state or {})
                if conflicting_keys:
                    raise ValueError(
                        "extra_state contains reserved checkpoint keys: "
                        f"{sorted(conflicting_keys)}"
                    )

                # Preserve the existing flat extra-state layout after validating its keys.
                payload: dict[str, Any] = {"state_dict": model_or_path.state_dict()}
                if config is not None:
                    payload["config"] = config
                if optimizer is not None:
                    payload["optimizer_state_dict"] = optimizer.state_dict()
                if epoch is not None:
                    payload["epoch"] = epoch
                if extra_state is not None:
                    payload.update(extra_state)
            else:
                payload = model_or_path.state_dict()

            buffer = io.BytesIO()
            torch.save(payload, buffer)
            buffer.seek(0)
            blob = self.bucket.blob(clean_path)
            # Use the same resumable chunk size as local-file checkpoint uploads.
            blob.chunk_size = GCS_UPLOAD_CHUNK_SIZE
            blob.upload_from_file(buffer, content_type="application/octet-stream")
            return self._to_uri(clean_path)

        raise TypeError(
            f"Expected torch.nn.Module, str, or Path; got {type(model_or_path).__name__}"
        )

    # --- LightGBM Models (.txt / .pkl) ---
    def save_lgb_model(self, model_or_path: Any, blob_path: str) -> str:
        """Uploads a LightGBM Booster/sklearn estimator (.txt or .pkl) or local file to GCS."""
        if isinstance(model_or_path, (str, Path)):
            content_type = (
                "text/plain"
                if str(model_or_path).endswith(".txt")
                else "application/octet-stream"
            )
            return self._upload_local_file(model_or_path, blob_path, content_type)

        clean_path = self._normalize_path(blob_path)
        blob = self.bucket.blob(clean_path)

        # Save as LightGBM native text format if blob_path ends with .txt
        if clean_path.endswith(".txt"):
            booster = getattr(model_or_path, "booster_", model_or_path)
            if not hasattr(booster, "model_to_string"):
                raise TypeError(
                    f"Expected LightGBM Booster, LGBMModel, or file path; got {type(model_or_path).__name__}"
                )
            blob.upload_from_string(
                booster.model_to_string(), content_type="text/plain"
            )
        else:
            # Save sklearn wrapper or Booster as .pkl bytes
            buffer = io.BytesIO()
            pickle.dump(model_or_path, buffer)
            buffer.seek(0)
            blob.upload_from_file(buffer, content_type="application/octet-stream")

        return self._to_uri(clean_path)

    def save_booster(self, *, model: lgb.Booster, blob_path: str) -> str:
        """Save a native LightGBM Booster to GCS and return its canonical URI."""
        # Store LightGBM's native text representation so it can be restored directly as a Booster.
        clean_path = self._normalize_path(blob_path)
        blob = self.bucket.blob(clean_path)
        blob.upload_from_string(model.model_to_string(), content_type="text/plain")
        return self._to_uri(clean_path)

    def load_booster(self, *, blob_path: str) -> lgb.Booster:
        """Load a native LightGBM Booster from a GCS object path or URI."""
        # Rebuild the Booster from native text bytes without using a temporary local file.
        model_bytes = self.get_model_file(blob_path)
        return lgb.Booster(model_str=model_bytes.decode("utf-8"))

    # --- PPO / Stable-Baselines3 Models (.zip) ---
    def save_ppo_model(self, model_or_path: Any, blob_path: str) -> str:
        """Uploads a Stable-Baselines3 PPO model or existing local .zip file to GCS."""
        if isinstance(model_or_path, (str, Path)):
            return self._upload_local_file(model_or_path, blob_path, "application/zip")

        if not hasattr(model_or_path, "save"):
            raise TypeError(
                f"Expected SB3 model with .save() or file path; got {type(model_or_path).__name__}"
            )

        clean_path = self._normalize_path(blob_path)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_zip = Path(tmp_dir) / "ppo_model.zip"
            model_or_path.save(str(tmp_zip))
            self.bucket.blob(clean_path).upload_from_filename(
                str(tmp_zip), content_type="application/zip"
            )

        return self._to_uri(clean_path)

    def get_model_file(self, blob_path: str) -> bytes:
        """Downloads and returns any exact model file (.pt, .txt, .pkl, .zip) as raw bytes."""
        blob = self.bucket.blob(self._normalize_path(blob_path))
        return blob.download_as_bytes()

    # --- CSV Files (.csv) ---
    def save_csv(
        self,
        *,
        df_or_path: pd.DataFrame | str | Path,
        blob_path: str,
        index: bool = False,
    ) -> str:
        """Uploads a pandas DataFrame or an existing local .csv file to GCS."""
        if isinstance(df_or_path, (str, Path)):
            return self._upload_local_file(df_or_path, blob_path, "text/csv")

        if isinstance(df_or_path, pd.DataFrame):
            # Serialize locally so pandas never selects gcsfs or separate credentials.
            csv_buffer = io.StringIO()
            df_or_path.to_csv(csv_buffer, index=index)

            # Upload through the already-authenticated bucket client used by other methods.
            clean_path = self._normalize_path(blob_path)
            blob = self.bucket.blob(clean_path)
            # Large DataFrames also use resumable transfers instead of one-shot uploads.
            blob.chunk_size = GCS_UPLOAD_CHUNK_SIZE
            blob.upload_from_string(
                csv_buffer.getvalue(), content_type="text/csv; charset=utf-8"
            )
            return self._to_uri(clean_path)

        raise TypeError(
            f"Expected pd.DataFrame, str, or Path; got {type(df_or_path).__name__}"
        )

    def get_csv_file(self, blob_path: str) -> bytes:
        """Downloads and returns the exact .csv file content as raw bytes."""
        blob = self.bucket.blob(self._normalize_path(blob_path))
        return blob.download_as_bytes()

    def load_csv(self, blob_path: str) -> pd.DataFrame:
        """Download CSV bytes with this bucket client, then parse them with pandas."""
        # Use the manager's credentials for the download instead of pandas' GCS filesystem.
        csv_bytes = self.get_csv_file(blob_path)

        # Parse the downloaded bytes in memory without creating a temporary local file.
        return pd.read_csv(io.BytesIO(csv_bytes))

    # --- JSON Files (.json) ---
    def save_json(
        self,
        data_or_path: dict[str, Any] | list[Any] | str | Path,
        blob_path: str,
        indent: int = 2,
    ) -> str:
        """Uploads a Python dict/list or an existing local .json file to GCS."""
        if isinstance(data_or_path, (str, Path)):
            return self._upload_local_file(data_or_path, blob_path, "application/json")

        if isinstance(data_or_path, (dict, list)):
            clean_path = self._normalize_path(blob_path)
            json_str = json.dumps(data_or_path, indent=indent, default=str)
            self.bucket.blob(clean_path).upload_from_string(
                json_str, content_type="application/json"
            )
            return self._to_uri(clean_path)

        raise TypeError(
            f"Expected dict, list, str, or Path; got {type(data_or_path).__name__}"
        )

    def get_json_file(self, blob_path: str) -> bytes:
        """Downloads and returns the exact .json file content as raw bytes."""
        blob = self.bucket.blob(self._normalize_path(blob_path))
        return blob.download_as_bytes()

    def load_json(self, blob_path: str) -> Any:
        """Downloads and parses a JSON file from GCS into a Python dict/list."""
        blob = self.bucket.blob(self._normalize_path(blob_path))
        return json.loads(blob.download_as_text())

    # --- Bucket Utilities ---

    def download_file(self, blob_path: str, local_path: str | Path) -> Path:
        """Downloads any file (.pt, .txt, .pkl, .zip, .csv, .json) directly to disk."""
        dest = Path(local_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        blob = self.bucket.blob(self._normalize_path(blob_path))
        blob.download_to_filename(str(dest))
        return dest

    def exists(self, blob_path: str) -> bool:
        """Checks if an object exists in the bucket."""
        return self.bucket.blob(self._normalize_path(blob_path)).exists()

    def list_files(self, prefix: str = "") -> list[str]:
        """Lists all object blob paths matching the given folder prefix."""
        clean_prefix = self._normalize_path(prefix) if prefix else ""
        blobs = self.bucket.list_blobs(prefix=clean_prefix)
        return [blob.name for blob in blobs if not blob.name.endswith("/")]

    def delete(self, blob_path: str, missing_ok: bool = True) -> bool:
        """Delete one object with a single GCS request.

        Return ``False`` for a missing object when ``missing_ok`` is true; otherwise
        raise ``FileNotFoundError`` with the object's canonical URI.
        """
        clean_path = self._normalize_path(blob_path)
        try:
            # Let the delete request report absence instead of checking existence first.
            self.bucket.blob(clean_path).delete()
            return True
        except NotFound as error:
            if missing_ok:
                return False
            raise FileNotFoundError(
                f"GCS object not found: {self._to_uri(clean_path)}"
            ) from error


# Shared singleton instance using your existing `bucket`
gcs = GCSStorageManager(bucket)
