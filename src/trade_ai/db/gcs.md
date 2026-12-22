To load your saved local model.pt into your GRU architecture, instantiate your GRU model class with the exact same hyperparameters used during training, load the state_dict via torch.load(..., weights_only=True), and call model.eval() before running inference.

## Upload behavior

`GCSStorageManager` configures the bucket for standard storage, uniform
bucket-level access, enforced public access prevention, and zero-second soft
delete retention. It attempts to create a missing bucket in `asia-south1`;
initialization therefore requires the relevant bucket-management permissions.

`save_model()` delegates PyTorch serialization to `save_model_mid_training()`
so both APIs produce the same checkpoint format. Local-file checkpoints and
CSV uploads use 5 MiB resumable upload chunks; DataFrame CSVs are serialized in
memory and sent through the configured `Bucket` client.

```python
import io
import torch
from gcs import gcs


def load_gru_checkpoint(uri_or_path: str, device: str = "cpu") -> tuple[YourGRUModel, dict]:
    pt_bytes = gcs.get_model_file(uri_or_path)
    checkpoint = torch.load(io.BytesIO(pt_bytes), map_location=device, weights_only=True)

    config = checkpoint["config"]

    # Instantiate dynamically without hardcoding architecture sizes
    model = YourGRUModel(
        input_size=config["input_size"],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        output_size=config["output_size"],
    ).to(device)

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, config

```


Key Details for Your Pipeline

• map_location=device. This is essential if you trained the GRU on a GPU (like Kaggle or Colab) and are now loading model.pt on a CPU-only VPS.
• model.eval(). Always call .eval() after load_state_dict(), otherwise any dropout inside your multi-layer GRU will stay active during predictions.
• Getting Probabilities from Logits. Since save_model() saved the raw model weights trained with nn.CrossEntropyLoss(), pass your input tensor through the model inside torch.no_grad() and apply torch.softmax(logits, dim=-1) to get your trading class probabilities.


# Unit test to match files bit by bit

```python
import hashlib
from pathlib import Path
from gcs import gcs

original = Path("local_model.pt").read_bytes()
gcs.save_model("local_model.pt", "models/short_gru/v1/model.pt")

downloaded = gcs.get_model_file("models/short_gru/v1/model.pt")

assert hashlib.sha256(original).hexdigest() == hashlib.sha256(downloaded).hexdigest()
```

# Usage `gcp.py

```python
import io
import pickle
import lightgbm as lgb
from stable_baselines3 import PPO
from gcs import gcs

# 1. Save LightGBM (.txt native string or .pkl sklearn model)
lgb_uri = gcs.save_lgb_model(lgb_model, "models/long_lgb/v1/model.txt")
# Save and load the Booster inside the sklearn-style model without handling serialized bytes.
booster_uri = gcs.save_booster(
    model=lgb_model.booster_, blob_path="models/long_lgb/v1/booster.txt"
)
booster = gcs.load_booster(blob_path=booster_uri)
# Or from an existing local file:
lgb_uri = gcs.save_lgb_model("artifacts/long_lgb.pkl", "models/long_lgb/v1/model.pkl")

# 2. Save PPO (.zip)
ppo_uri = gcs.save_ppo_model(ppo_agent, "models/ppo/v1/ppo_agent.zip")

# 3. Fetch raw bytes & load in your separate model loader class
lgb_bytes = gcs.get_model_file(lgb_uri)
booster = lgb.Booster(model_str=lgb_bytes.decode("utf-8"))  # For .txt
# model = pickle.loads(lgb_bytes)                           # For .pkl

ppo_bytes = gcs.get_model_file(ppo_uri)
ppo_agent = PPO.load(io.BytesIO(ppo_bytes), device="cpu")
```

## model_loader.py is the example usage to load model & files from gcs

example usage 

```python
from model_loader import ModelArtifactLoader, ModelType
from your_gru_module import YourGRUModel

loader = ModelArtifactLoader(gru_cls=YourGRUModel, device="cpu")

# Map of model types to their GCS URIs (e.g., fetched from Firestore)
model_uris: dict[ModelType, str] = {
    "long_lgb": "gs://trade-ai-bucket/models/long_lgb/v1/model.txt",
    "short_lgb": "gs://trade-ai-bucket/models/short_lgb/v1/model.pkl",
    "long_gru": "gs://trade-ai-bucket/models/long_gru/v1/model.pt",
    "short_gru": "gs://trade-ai-bucket/models/short_gru/v1/model.pt",
    "ppo": "gs://trade-ai-bucket/models/ppo/v1/ppo_agent.zip",
}

# Load all 5 models cleanly in a loop
loaded_models = {
    m_type: loader.load_artifact(m_type, uri)
    for m_type, uri in model_uris.items()
}

# Access any loaded model and its config
short_gru = loaded_models["short_gru"].model
short_gru_cfg = loaded_models["short_gru"].config
ppo_agent = loaded_models["ppo"].model
```

# downloading GCS file example

```python
from gcs import gcs

saved_path = gcs.download_file(
    "gs://trade-ai-bucket/models/short_gru/v1/model.pt",
    "saved_models/short_gru/model.pt",
)
```

```python
from gcs import gcs

saved_path = gcs.download_file(
    "gs://trade-ai-bucket/models/short_gru/v1/model.pt",
    "saved_models/short_gru/model.pt",
)
```

```python
from model_loader import ModelType, download_all_artifacts

model_uris: dict[ModelType, str] = {
    "long_lgb": "gs://trade-ai-bucket/models/long_lgb/v1/model.txt",
    "short_lgb": "gs://trade-ai-bucket/models/short_lgb/v1/model.pkl",
    "long_gru": "gs://trade-ai-bucket/models/long_gru/v1/model.pt",
    "short_gru": "gs://trade-ai-bucket/models/short_gru/v1/model.pt",
    "ppo": "gs://trade-ai-bucket/models/ppo/v1/ppo_agent.zip",
}

local_files = download_all_artifacts(model_uris, dest_dir="saved_models/v1")

for model_type, path in local_files.items():
    print(f"{model_type}: {path}")
# long_lgb: saved_models/v1/long_lgb.txt
# short_lgb: saved_models/v1/short_lgb.pkl
# long_gru: saved_models/v1/long_gru.pt
# short_gru: saved_models/v1/short_gru.pt
# ppo: saved_models/v1/ppo.zip
```

```python
from model_loader import ModelType, download_all_artifacts

model_uris: dict[ModelType, str] = {
    "long_lgb": "gs://trade-ai-bucket/models/long_lgb/v1/model.txt",
    "short_lgb": "gs://trade-ai-bucket/models/short_lgb/v1/model.pkl",
    "long_gru": "gs://trade-ai-bucket/models/long_gru/v1/model.pt",
    "short_gru": "gs://trade-ai-bucket/models/short_gru/v1/model.pt",
    "ppo": "gs://trade-ai-bucket/models/ppo/v1/ppo_agent.zip",
}

local_files = download_all_artifacts_concurrent(model_uris, dest_dir="saved_models/v1")
```

# How to inspect the exact layer keys and tensor shapes inside one of your saved .pt files

To inspect the exact layer keys and tensor shapes inside a saved .pt file, load it with torch.load(..., map_location="cpu", weights_only=True) and iterate over the state_dict items to print each key's .shape and .dtype.

Inspecting a Local .pt File (or Direct from GCS)


```python
import io
import torch
from gcs import gcs  # Optional: if inspecting directly from GCS

# Option A: Load from a local .pt file
checkpoint = torch.load("saved_models/v1/short_gru.pt", map_location="cpu", weights_only=True)

# Option B: Or inspect directly from GCS without saving to disk
# pt_bytes = gcs.get_model_file("models/short_gru/v1/model.pt")
# checkpoint = torch.load(io.BytesIO(pt_bytes), map_location="cpu", weights_only=True)

# Handle both bundled {"state_dict": ..., "config": ...} and plain state_dict
if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    print("Config:", checkpoint.get("config"))
    state_dict = checkpoint["state_dict"]
else:
    state_dict = checkpoint

# Print every layer key, tensor shape, and dtype
print(f"\n{'Layer Key':<30} {'Shape':<20} {'Dtype'}")
print("-" * 65)
for key, tensor in state_dict.items():
    print(f"{key:<30} {str(tuple(tensor.shape)):<20} {tensor.dtype}")
```


Example Output

Running this on a 2-layer GRU (input_size=12, hidden_size=64, output_size=3) prints:

Config: {'input_size': 12, 'hidden_size': 64, 'num_layers': 2, 'dropout': 0.2, 'output_size': 3}

Layer Key                      Shape                Dtype
-----------------------------------------------------------------
gru.weight_ih_l0               (192, 12)            torch.float32
gru.weight_hh_l0               (192, 64)            torch.float32
gru.bias_ih_l0                 (192,)               torch.float32
gru.bias_hh_l0                 (192,)               torch.float32
gru.weight_ih_l1               (192, 64)            torch.float32
gru.weight_hh_l1               (192, 64)            torch.float32
gru.bias_ih_l1                 (192,)               torch.float32
gru.bias_hh_l1                 (192,)               torch.float32
fc.weight                      (3, 64)              torch.float32
fc.bias                        (3,)                 torch.float32



Quick Tips for Reading GRU Shapes

• 192 in (192, 12): A GRU has 3 internal gates (reset, update, new), so 3 × hidden_size = 3 × 64 = 192.
• Inferring input_size and hidden_size if config was omitted: gru.weight_ih_l0.shape[1] gives your exact input_size (12), and gru.weight_hh_l0.shape[1] gives your exact hidden_size (64).

Quick One-Liner via uv run:

```bash
uv run python -c "import torch; d=torch.load('saved_models/v1/short_gru.pt', map_location='cpu', weights_only=True); sd=d.get('state_dict', d); print('\n'.join(f'{k}: {tuple(v.shape)}' for k,v in sd.items()))"
```

## You can inspect your saved LightGBM (.txt / .pkl) and PPO (.zip) models using built-in attributes on the loaded objects—or even peek inside a PPO .zip archive without loading it into PyTorch at all.

1. Inspecting LightGBM (.txt or .pkl)

Whether you load a native lgb.Booster (.txt) or an LGBMClassifier/LGBMRegressor (.pkl), you can extract its feature names, tree count, objective, and parameters directly:
```python
import io
import pickle
import lightgbm as lgb
from gcs import gcs  # Optional: if inspecting directly from GCS

# Load from local file (or use gcs.get_model_file(uri))
booster = lgb.Booster(model_file="saved_models/v1/long_lgb.txt")

# If loading a .pkl sklearn wrapper instead, grab its underlying booster:
# with open("saved_models/v1/short_lgb.pkl", "rb") as f:
#     sklearn_model = pickle.load(f)
# booster = sklearn_model.booster_

print("Num Trees:     ", booster.num_trees())
print("Num Features:  ", booster.num_feature())
print("Best Iteration:", booster.best_iteration)
print("Objective:     ", booster.params.get("objective"))
print("Feature Names: ", booster.feature_name())
print("All Params:    ", booster.params)
```

2. Inspecting PPO / Stable-Baselines3 (.zip)

Stable-Baselines3 .zip files are standard zip archives containing data (JSON-encoded hyperparameters, observation/action spaces, and SB3 version) alongside policy.pth (the PyTorch weights).

Option A: Using PPO.load() (Full Model Inspection)

```python
from stable_baselines3 import PPO

agent = PPO.load("saved_models/v1/ppo.zip", device="cpu")

print("Observation Space:", agent.observation_space)  # e.g., Box(..., shape=(256, 10))
print("Action Space:     ", agent.action_space)       # e.g., Discrete(3)
print("Policy Class:     ", type(agent.policy).__name__)
print("Learning Rate:    ", agent.learning_rate)
print("Gamma / Clip:     ", agent.gamma, agent.clip_range(1.0))

# Inspect the underlying PyTorch policy network layers & shapes
print("\nPolicy State Dict:")
for key, tensor in agent.policy.state_dict().items():
    print(f"  {key:<35} {tuple(tensor.shape)}")
```

Option B: Fast Zero-Load Inspection via zipfile

If you only want to check the metadata inside ppo.zip without initializing PyTorch or Stable-Baselines3:
```python
import json
import zipfile

with zipfile.ZipFile("saved_models/v1/ppo.zip", "r") as zf:
    print("Archive contents:", zf.namelist())
    # ['data', 'pytorch_variables.pth', 'policy.pth', 'policy.optimizer.pth', '_stable_baselines3_version', 'system_info.txt']

    meta = json.loads(zf.read("data").decode("utf-8"))
    print("Observation Space:", meta.get("observation_space"))
    print("Action Space:     ", meta.get("action_space"))
    print("Policy Kwargs:    ", meta.get("policy_kwargs"))
``` 

Quick uv run One-Liners

• LightGBM .txt:bash
```bash
uv run python -c "import lightgbm as lgb; b=lgb.Booster(model_file='saved_models/v1/long_lgb.txt'); print('Trees:', b.num_trees(), 'Features:', b.feature_name())"
```
• PPO .zip:bash
```bash
uv run python -c "import zipfile, json; z=zipfile.ZipFile('saved_models/v1/ppo.zip'); d=json.loads(z.read('data')); print('Obs:', d['observation_space'], 'Act:', d['action_space'])"
```

# Saving a Resumable Checkpoint During Training

At the end of each epoch (or whenever validation loss improves), save the model, optimizer, and epoch to GCS:
```python
from gcs import gcs

# Inside your training loop after each epoch:
gcs.save_model_mid_training(
    model,
    "checkpoints/short_gru/latest.pt",
    config=gru_config,
    optimizer=optimizer,
    epoch=epoch,
    extra_state={
        "best_val_loss": best_val_loss,
        "scheduler_state_dict": scheduler.state_dict(),  # Optional if using LR scheduler
    },
)
```

`extra_state` is kept in the checkpoint's existing top-level layout for
compatibility with the restore examples below. Its keys must not be
`state_dict`, `config`, `optimizer_state_dict`, or `epoch`; the uploader rejects
those collisions rather than letting caller data replace checkpoint fields.

1. Resuming Training from the GCS Checkpoint

When restarting a training run (e.g., on Colab, Kaggle, or your VPS), fetch the checkpoint bytes, restore the model and optimizer states after moving the model to device, and start from epoch + 1:
```python
import io
import torch
from gcs import gcs

def resume_gru_training(
    uri_or_path: str,
    gru_cls: type[torch.nn.Module],
    optimizer_cls: type[torch.optim.Optimizer],
    lr: float = 1e-3,
    device: str = "cpu",
) -> tuple[torch.nn.Module, torch.optim.Optimizer, int, float]:
    """Restores model, optimizer, next start_epoch, and best_val_loss from GCS."""
    pt_bytes = gcs.get_model_file(uri_or_path)
    checkpoint = torch.load(io.BytesIO(pt_bytes), map_location=device, weights_only=True)

    cfg = checkpoint["config"]
    model = gru_cls(
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg.get("dropout", 0.0),
        output_size=cfg["output_size"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])

    # Initialize optimizer AFTER model.to(device) so state tensors land on the right device
    optimizer = optimizer_cls(model.parameters(), lr=lr)
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    start_epoch = checkpoint.get("epoch", -1) + 1
    best_val_loss = checkpoint.get("best_val_loss", float("inf"))

    model.train()
    return model, optimizer, start_epoch, best_val_loss

# --- Usage ---
model, optimizer, start_epoch, best_val_loss = resume_gru_training(
    "gs://trade-ai-bucket/checkpoints/short_gru/latest.pt",
    gru_cls=YourGRUModel,
    optimizer_cls=torch.optim.AdamW,
    device="cuda",
)

for epoch in range(start_epoch, total_epochs):
    # Resumes seamlessly from the next epoch with Adam momentum & LR state intact
    ...
```


Key Details to Avoid Common Bugs

• Order of .to(device) and optimizer.load_state_dict(). Always move model.to(device) and instantiate optimizer before calling optimizer.load_state_dict(), ensuring Adam's momentum buffers (exp_avg, exp_avg_sq) match the model's device.
• Inference Compatibility. Your inference loader (ModelArtifactLoader._load_gru()) works on this exact same .pt file without changes—it simply reads state_dict and config while ignoring optimizer_state_dict and epoch.

# To preserve bit-for-bit reproducibility when resuming training from a GCS checkpoint, save the torch.get_rng_state() (and torch.cuda.get_rng_state_all() if using CUDA, plus your custom generator.get_state() if using a seeded torch.Generator) inside extra_state.

One critical PyTorch detail: RNG state tensors must always be torch.ByteTensor (uint8) on CPU, even when restoring onto a CUDA training run—so load the checkpoint with map_location="cpu" first, restore RNG states, and then move the model to device.

1. Saving RNG & torch.Generator State in extra_state

```python
import torch
from gcs import gcs

# Example: if you use a custom generator for DataLoader shuffling
train_generator = torch.Generator().manual_seed(42)

# Inside your training loop after each epoch:
rng_state = {
    "torch_cpu": torch.get_rng_state(),
    "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    "dataloader_gen": train_generator.get_state(),
}

gcs.save_model(
    model,
    "checkpoints/short_gru/latest.pt",
    config=gru_config,
    optimizer=optimizer,
    epoch=epoch,
    extra_state={
        "best_val_loss": best_val_loss,
        "rng_state": rng_state,
    },
)
```

1. Restoring RNG & torch.Generator State on Resume

```python
import io
import torch
from gcs import gcs

def resume_gru_training(
    uri_or_path: str,
    gru_cls: type[torch.nn.Module],
    optimizer_cls: type[torch.optim.Optimizer],
    lr: float = 1e-3,
    device: str = "cpu",
) -> tuple[torch.nn.Module, torch.optim.Optimizer, torch.Generator, int, float]:
    """Restores model, optimizer, RNG/Generator states, start_epoch, and best_val_loss."""
    pt_bytes = gcs.get_model_file(uri_or_path)

    # Load on CPU first so RNG ByteTensors remain CPU uint8 tensors
    checkpoint = torch.load(io.BytesIO(pt_bytes), map_location="cpu", weights_only=True)

    cfg = checkpoint["config"]
    model = gru_cls(
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg.get("dropout", 0.0),
        output_size=cfg["output_size"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])

    optimizer = optimizer_cls(model.parameters(), lr=lr)
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Restore global CPU/CUDA RNG states & custom DataLoader generator
    train_generator = torch.Generator()
    if rng := checkpoint.get("rng_state"):
        if rng.get("torch_cpu") is not None:
            torch.set_rng_state(rng["torch_cpu"].cpu())
        if torch.cuda.is_available() and rng.get("torch_cuda") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["torch_cuda"]])
        if rng.get("dataloader_gen") is not None:
            train_generator.set_state(rng["dataloader_gen"].cpu())

    start_epoch = checkpoint.get("epoch", -1) + 1
    best_val_loss = checkpoint.get("best_val_loss", float("inf"))

    model.train()
    return model, optimizer, train_generator, start_epoch, best_val_loss
```

Key Pitfalls Prevented

• map_location="cpu" during torch.load(). torch.set_rng_state() throws a TypeError: RNG state must be a torch.ByteTensor if loaded directly onto cuda. Loading on "cpu" first keeps the RNG state tensors on CPU while .to(device) moves the model weights to GPU/CPU cleanly.
• Custom torch.Generator continuity. If you also re-seed per epoch (e.g., train_generator.manual_seed(base_seed + epoch)), restoring dataloader_gen ensures exact mid-epoch or next-epoch DataLoader batch order even if you change epoch ranges.
• Safe with weights_only=True. Since all get_state() outputs are standard torch.ByteTensor objects, weights_only=True loads them without warnings or security compromises.


# Add a non-blocking background upload helper (save_model_async) so uploading checkpoints to GCS doesn't pause your GPU/CPU training loop between epochs

To upload checkpoints to Google Cloud Storage without blocking your GPU/CPU training loop between epochs, add a save_model_async() method to GCSStorageManager.
A critical thread-safety detail when saving PyTorch models asynchronously: serialize the checkpoint into an in-memory io.BytesIO buffer on the main training thread first, then hand off only the network upload to a single background worker thread. If a background thread called model.state_dict() directly while the next epoch was already updating weights, it would cause race conditions or CUDA stream conflicts.

1. Add save_model_async() to GCSStorageManager in gcs.py

```python
from concurrent.futures import Future, ThreadPoolExecutor
import copy
import io
from pathlib import Path
from typing import Any

import torch
from google.cloud.storage import Bucket

class GCSStorageManager:
    def __init__(self, bucket: Bucket):
        self.bucket = bucket
        self._bucket_prefix = f"gs://{self.bucket.name}/"
        # Single worker preserves upload order (latest epoch won't be overwritten by an older slow upload)
        self._upload_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="gcs-bg-upload"
        )

    # ... keep existing _normalize_path, _to_uri, save_model, etc. ...

    def _serialize_model_payload(
        self,
        model: torch.nn.Module,
        config: dict[str, Any] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        epoch: int | None = None,
        extra_state: dict[str, Any] | None = None,
    ) -> io.BytesIO:
        """Captures a thread-safe snapshot of model & optimizer tensors into BytesIO."""
        has_metadata = any(
            x is not None for x in (config, optimizer, epoch, extra_state)
        )

        if has_metadata:
            # Clone CPU tensors so the next training step cannot mutate weights mid-serialization
            state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            payload: dict[str, Any] = {"state_dict": state_dict}
            if config is not None:
                payload["config"] = copy.deepcopy(config)
            if optimizer is not None:
                payload["optimizer_state_dict"] = copy.deepcopy(optimizer.state_dict())
            if epoch is not None:
                payload["epoch"] = epoch
            if extra_state is not None:
                reserved_keys = {
                    "state_dict",
                    "config",
                    "optimizer_state_dict",
                    "epoch",
                }
                conflicting_keys = reserved_keys.intersection(extra_state)
                if conflicting_keys:
                    raise ValueError(
                        f"extra_state contains reserved keys: {sorted(conflicting_keys)}"
                    )
                payload.update(copy.deepcopy(extra_state))
        else:
            payload = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

        buffer = io.BytesIO()
        torch.save(payload, buffer)
        buffer.seek(0)
        return buffer

    def save_model_async(
        self,
        model_or_path: torch.nn.Module | str | Path,
        blob_path: str,
        config: dict[str, Any] | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        epoch: int | None = None,
        extra_state: dict[str, Any] | None = None,
    ) -> Future[str]:
        """Snapshots the model immediately on the main thread and uploads to GCS in the background."""
        clean_path = self._normalize_path(blob_path)
        uri = self._to_uri(clean_path)

        if isinstance(model_or_path, (str, Path)):
            local_path = Path(model_or_path)
            if not local_path.is_file():
                raise FileNotFoundError(f"Model file not found at: {local_path}")

            def _upload_file() -> str:
                self.bucket.blob(clean_path).upload_from_filename(
                    str(local_path), content_type="application/octet-stream"
                )
                return uri

            return self._upload_executor.submit(_upload_file)

        if isinstance(model_or_path, torch.nn.Module):
            buffer = self._serialize_model_payload(
                model_or_path,
                config=config,
                optimizer=optimizer,
                epoch=epoch,
                extra_state=extra_state,
            )

            def _upload_buffer() -> str:
                self.bucket.blob(clean_path).upload_from_file(
                    buffer, content_type="application/octet-stream"
                )
                return uri

            return self._upload_executor.submit(_upload_buffer)

        raise TypeError(
            f"Expected torch.nn.Module, str, or Path; got {type(model_or_path).__name__}"
        )

    def flush_uploads(self) -> None:
        """Blocks until all queued background uploads finish (call at end of training)."""
        self._upload_executor.shutdown(wait=True)
        # Re-create executor in case another training run starts in the same process
        self._upload_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="gcs-bg-upload"
        )
```

1. Usage Inside Your Training Loop

```python
from concurrent.futures import Future
from gcs import gcs

pending_upload: Future[str] | None = None

for epoch in range(start_epoch, total_epochs):
    train_loss = train_one_epoch(...)
    val_loss = validate(...)

    # Optional: check if the previous epoch's background upload raised any error
    if pending_upload is not None and pending_upload.done():
        pending_upload.result()

    # Non-blocking save: returns immediately while GCS uploads in the background
    pending_upload = gcs.save_model_async(
        model,
        "checkpoints/short_gru/latest.pt",
        config=gru_config,
        optimizer=optimizer,
        epoch=epoch,
        extra_state={"best_val_loss": best_val_loss, "rng_state": rng_state},
    )

# Wait for the final checkpoint upload to finish before your script exits
gcs.flush_uploads()
```

Why This Design Prevents Subtle Training Bugs

• Zero Race Conditions. Detaching and cloning tensors onto CPU in _serialize_model_payload() takes ~1–5 milliseconds on the main thread, guaranteeing the next epoch's forward/backward pass never mutates weights while torch.save() is running.
• Ordered Uploads (max_workers=1). Using a single background worker guarantees FIFO ordering—if epoch 4 takes longer to upload than epoch 5, epoch 4 can never finish late and overwrite latest.pt with older weights.
• Clean Process Exit. Calling gcs.flush_uploads() after the training loop ensures Python doesn't terminate mid-upload when your script finishes.
