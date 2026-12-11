"""Runtime capability helpers shared by the active GRU trainer."""

import torch

# DES-1 CPU type selector helper functions


def _select_cpu_amp_dtype() -> torch.dtype | None:
    """Return bfloat16 only when CPU hardware support is detected."""
    # CUDA training uses its own autocast policy rather than the CPU capability.
    if torch.cuda.is_available():
        return None

    # Prefer PyTorch's native capability check when the installed version exposes it.
    is_amx_bf16 = getattr(
        getattr(torch._C, "_cpu", None), "_is_amx_bf16_supported", None
    )
    if callable(is_amx_bf16) and is_amx_bf16():
        return torch.bfloat16

    # Fall back to Linux CPU flags for builds without the native capability helper.
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            flags = cpuinfo.read()
        if "amx_bf16" in flags or "avx512_bf16" in flags:
            return torch.bfloat16
    except OSError:
        pass

    return None


def _select_cuda_amp_dtype() -> torch.dtype | None:
    """Return bfloat16 when CUDA hardware supports native bf16."""
    if not torch.cuda.is_available():
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None


CPU_AMP_DTYPE = _select_cpu_amp_dtype()
CUDA_AMP_DTYPE = _select_cuda_amp_dtype()


def amp_dtype_for_device(device: torch.device) -> torch.dtype | None:
    """Return the hardware-supported autocast dtype for the target device."""
    if device.type == "cpu":
        return CPU_AMP_DTYPE
    if device.type == "cuda":
        return CUDA_AMP_DTYPE
    return None


# DES-2 GRU training helper functions

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from torch import nn
from torch.utils.data import DataLoader

from trade_ai.logger import logger
from trade_ai.model.models import GRUTradingBrain

from .dataBuilder.gru_data_loader import make_gru_DataLoader
from .gru_data_types import GRUDatasetPartition


def atomic_torch_save(checkpoint: dict[str, object], path: Path) -> None:
    """Save a GRU checkpoint in place only after serialization completes."""
    temporary_path: str | None = None
    try:
        with NamedTemporaryFile(
            suffix=path.suffix,
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def forward_and_loss(
    model: nn.Module,
    batch_X: torch.Tensor,
    batch_y: torch.Tensor,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one training or validation batch with CPU bfloat16 autocast when available."""
    # Keep parameters and optimizer state in float32 while autocast selects eligible CPU ops.
    amp_dtype = amp_dtype_for_device(device)
    if amp_dtype is not None:
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=True,
        ):
            logits = model(batch_X)
            loss = criterion(logits.float(), batch_y)
        return logits, loss

    # Non-CPU devices retain the source trainer's float32 execution path.
    logits = model(batch_X)
    return logits, criterion(logits, batch_y)


def _forward_logits(
    model: nn.Module,
    batch_X: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Run prediction with the same CPU autocast mode used by this trainer."""
    amp_dtype = amp_dtype_for_device(device)
    if amp_dtype is not None:
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=True,
        ):
            return model(batch_X).float()
    return model(batch_X)


def predict_gru_partition(
    model: GRUTradingBrain,
    partition: GRUDatasetPartition,
    batch_size: int,
    device: torch.device,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return probabilities and endpoint metadata in matching ticker order."""
    metadata_parts: list[pd.DataFrame] = []
    probability_parts: list[np.ndarray] = []
    model.eval()
    loader = make_gru_DataLoader(partition, batch_size, False, device)
    # Metadata uses the same sorted ticker order as ConcatDataset above.
    for ticker in sorted(partition):
        metadata = partition[ticker][1]
        if not metadata.empty:
            metadata_parts.append(metadata)
    with torch.inference_mode():
        for batch_index, (batch_X, _) in enumerate(loader, start=1):
            batch_X = batch_X.to(device, non_blocking=True)
            logits = _forward_logits(model, batch_X, device)
            probabilities = torch.softmax(logits.float(), dim=1)
            probability_parts.append(probabilities.cpu().numpy())
            if batch_index % 25 == 0:
                logger.info("GRU prediction progress: batches=%d", batch_index)
    if not metadata_parts:
        raise RuntimeError("GRU prediction partition produced no sequences")
    return (
        pd.concat(metadata_parts, ignore_index=True),
        np.concatenate(probability_parts, axis=0),
    )


def evaluate_dataset(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, int, int, np.ndarray]:
    """Return loss, overall accuracy counts, and a true-vs-predicted class matrix."""
    total_loss = 0.0
    correct = 0
    sample_count = 0
    # Rows are true encoded labels and columns are predicted encoded labels.
    class_confusion = torch.zeros((3, 3), dtype=torch.int64, device=device)
    model.eval()
    with torch.no_grad():
        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            logits, loss = forward_and_loss(
                model,
                batch_X,
                batch_y,
                criterion,
                device,
            )
            predicted = logits.argmax(dim=1)
            total_loss += loss.item() * len(batch_y)
            correct += int((predicted == batch_y).sum().item())
            # Accumulate all class pairs on-device, then transfer the matrix once.
            encoded_pairs = batch_y * 3 + predicted
            class_confusion += torch.bincount(encoded_pairs, minlength=9).reshape(3, 3)
            sample_count += len(batch_y)
    return (
        total_loss / sample_count if sample_count else float("nan"),
        correct,
        sample_count,
        class_confusion.cpu().numpy(),
    )
