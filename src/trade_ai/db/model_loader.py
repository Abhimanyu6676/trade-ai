import io
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import torch
from stable_baselines3 import PPO

from .gcs import gcs  # Adjust import path to match your module structure

ModelType = Literal["long_lgb", "short_lgb", "long_gru", "short_gru", "ppo"]


@dataclass
class LoadedArtifact:
    """Container holding the instantiated model and optional checkpoint metadata."""

    model_type: ModelType
    model: Any
    config: dict[str, Any] | None = None


class ModelArtifactLoader:
    """Downloads and instantiates GRU, LightGBM, and PPO models from GCS."""

    def __init__(self, gru_cls: type[torch.nn.Module], device: str | None = None):
        self.gru_cls = gru_cls
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def load_artifact(
        self,
        model_type: ModelType,
        uri_or_path: str,
        gru_fallback_config: dict[str, Any] | None = None,
    ) -> LoadedArtifact:
        """Fetches raw bytes from GCS and routes to the proper loader by model_type."""
        raw_bytes = gcs.get_model_file(uri_or_path)

        match model_type:
            case "long_gru" | "short_gru":
                return self._load_gru(
                    model_type, raw_bytes, fallback_config=gru_fallback_config
                )
            case "long_lgb" | "short_lgb":
                return self._load_lgb(model_type, raw_bytes, uri_or_path)
            case "ppo":
                return self._load_ppo(model_type, raw_bytes)
            case _:
                raise ValueError(f"Unsupported model_type: '{model_type}'")

    def _load_gru(
        self,
        model_type: ModelType,
        raw_bytes: bytes,
        fallback_config: dict[str, Any] | None = None,
    ) -> LoadedArtifact:
        checkpoint = torch.load(
            io.BytesIO(raw_bytes), map_location=self.device, weights_only=True
        )

        # Supports both bundled {"state_dict": ..., "config": ...} and plain state_dict
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
            config = checkpoint.get("config") or fallback_config
        else:
            state_dict = checkpoint
            config = fallback_config

        if not config:
            raise ValueError(
                f"No architecture config found inside '{model_type}' checkpoint and no fallback provided."
            )

        model = self.gru_cls(
            input_size=config["input_size"],
            hidden_size=config["hidden_size"],
            num_layers=config["num_layers"],
            dropout=config.get("dropout", 0.0),
            output_size=config["output_size"],
        ).to(self.device)

        model.load_state_dict(state_dict)
        model.eval()
        return LoadedArtifact(model_type=model_type, model=model, config=config)

    def _load_lgb(
        self, model_type: ModelType, raw_bytes: bytes, uri_or_path: str
    ) -> LoadedArtifact:
        if uri_or_path.endswith(".txt"):
            booster = lgb.Booster(model_str=raw_bytes.decode("utf-8"))
            return LoadedArtifact(model_type=model_type, model=booster)

        model = pickle.loads(raw_bytes)
        return LoadedArtifact(model_type=model_type, model=model)

    def _load_ppo(self, model_type: ModelType, raw_bytes: bytes) -> LoadedArtifact:
        agent = PPO.load(io.BytesIO(raw_bytes), device=self.device)
        return LoadedArtifact(model_type=model_type, model=agent)

    def download_all_artifacts(
        self,
        model_uris: dict[ModelType, str],
        dest_dir: str | Path = "saved_models",
    ) -> dict[ModelType, Path]:
        """Downloads all model artifacts from GCS into `dest_dir` and returns local paths."""
        base_dir = Path(dest_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: dict[ModelType, Path] = {}

        for model_type, uri in model_uris.items():
            # Preserve original extension (.pt, .txt, .pkl, .zip)
            suffix = Path(uri).suffix or ".bin"
            local_path = base_dir / f"{model_type}{suffix}"

            raw_bytes = gcs.get_model_file(uri)
            local_path.write_bytes(raw_bytes)
            saved_paths[model_type] = local_path

        return saved_paths

    def download_all_artifacts_concurrent(
        self,
        model_uris: dict[ModelType, str],
        dest_dir: str | Path = "saved_models",
        max_workers: int = 5,
    ) -> dict[ModelType, Path]:
        """Downloads all model artifacts from GCS concurrently into `dest_dir`."""
        base_dir = Path(dest_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

        def _download_one(model_type: ModelType, uri: str) -> tuple[ModelType, Path]:
            suffix = Path(uri).suffix or ".bin"
            local_path = base_dir / f"{model_type}{suffix}"
            raw_bytes = gcs.get_model_file(uri)
            local_path.write_bytes(raw_bytes)
            return model_type, local_path

        saved_paths: dict[ModelType, Path] = {}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_download_one, m_type, uri): m_type
                for m_type, uri in model_uris.items()
            }
            for future in as_completed(futures):
                m_type, local_path = (
                    future.result()
                )  # Propagates any GCS error immediately
                saved_paths[m_type] = local_path

        # Preserve original dictionary key ordering
        return {m_type: saved_paths[m_type] for m_type in model_uris}
