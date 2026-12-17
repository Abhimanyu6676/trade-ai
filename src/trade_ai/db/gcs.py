import io
import json
import pickle
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from google.cloud.storage import Bucket

from .firestore import bucket  # Adjust import path to match your module name


class GCSStorageManager:
    """Helper class for saving/fetching GRU, LightGBM, PPO, CSV, and JSON files in GCS."""

    def __init__(self, bucket: Bucket):
        self.bucket = bucket
        self._bucket_prefix = f"gs://{self.bucket.name}/"

    def _normalize_path(self, path_or_uri: str) -> str:
        """Strips 'gs://<bucket-name>/' and leading '/' to return a clean blob path."""
        if path_or_uri.startswith(self._bucket_prefix):
            return path_or_uri[len(self._bucket_prefix) :].lstrip("/")
        if path_or_uri.startswith("gs://"):
            raise ValueError(
                f"URI '{path_or_uri}' does not belong to bucket '{self.bucket.name}'"
            )
        return path_or_uri.lstrip("/")

    def _to_uri(self, path_or_uri: str) -> str:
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
        blob.upload_from_filename(str(path), content_type=content_type)
        return self._to_uri(clean_path)

    # --- GRU / PyTorch Models (.pt / .pth) ---
    def save_model(
        self,
        model_or_path: torch.nn.Module | str | Path,
        blob_path: str,
        config: dict[str, Any] | None = None,
    ) -> str:
        """Uploads a PyTorch model (optionally with config) or local .pt file to GCS."""
        if isinstance(model_or_path, (str, Path)):
            return self._upload_local_file(
                model_or_path, blob_path, "application/octet-stream"
            )

        if isinstance(model_or_path, torch.nn.Module):
            clean_path = self._normalize_path(blob_path)
            payload = (
                {"state_dict": model_or_path.state_dict(), "config": config}
                if config is not None
                else model_or_path.state_dict()
            )
            buffer = io.BytesIO()
            torch.save(payload, buffer)
            buffer.seek(0)
            self.bucket.blob(clean_path).upload_from_file(
                buffer, content_type="application/octet-stream"
            )
            return self._to_uri(clean_path)

        raise TypeError(
            f"Expected torch.nn.Module, str, or Path; got {type(model_or_path).__name__}"
        )

    def save_model_mid_training(
        self,
        model_or_path: torch.nn.Module | str | Path,
        blob_path: str,
        config: dict[str, Any] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        epoch: int | None = None,
        extra_state: dict[str, Any] | None = None,
    ) -> str:
        """Uploads a PyTorch model (optionally with config, optimizer, and epoch) to GCS."""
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
            self.bucket.blob(clean_path).upload_from_file(
                buffer, content_type="application/octet-stream"
            )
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
        df_or_path: pd.DataFrame | str | Path,
        blob_path: str,
        index: bool = False,
    ) -> str:
        """Uploads a pandas DataFrame or an existing local .csv file to GCS."""
        if isinstance(df_or_path, (str, Path)):
            return self._upload_local_file(df_or_path, blob_path, "text/csv")

        if isinstance(df_or_path, pd.DataFrame):
            uri = self._to_uri(blob_path)
            df_or_path.to_csv(uri, index=index)
            return uri

        raise TypeError(
            f"Expected pd.DataFrame, str, or Path; got {type(df_or_path).__name__}"
        )

    def get_csv_file(self, blob_path: str) -> bytes:
        """Downloads and returns the exact .csv file content as raw bytes."""
        blob = self.bucket.blob(self._normalize_path(blob_path))
        return blob.download_as_bytes()

    def load_csv(self, blob_path: str) -> pd.DataFrame:
        """Reads a CSV directly from GCS into a pandas DataFrame."""
        return pd.read_csv(self._to_uri(blob_path))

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
        """Deletes a single file from GCS. Returns True if deleted, False if missing."""
        clean_path = self._normalize_path(blob_path)
        blob = self.bucket.blob(clean_path)
        if not blob.exists():
            if missing_ok:
                return False
            raise FileNotFoundError(f"GCS object not found: {self._to_uri(clean_path)}")
        blob.delete()
        return True


# Shared singleton instance using your existing `bucket`
gcs = GCSStorageManager(bucket)
