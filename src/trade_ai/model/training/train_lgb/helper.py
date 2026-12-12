import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import lightgbm as lgb


def atomic_booster_save(model: lgb.Booster, path: Path):
    temporary_model_path: str | None = None
    try:
        with NamedTemporaryFile(
            suffix=path.suffix,
            dir=path.parent,
            delete=False,
        ) as temporary_model:
            temporary_model_path = temporary_model.name
        model.save_model(temporary_model_path)
        os.replace(temporary_model_path, path)
    finally:
        if temporary_model_path and os.path.exists(temporary_model_path):
            os.unlink(temporary_model_path)
