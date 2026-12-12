from typing import cast

import torch
from torch.utils.data import DataLoader, default_collate

from ..gru_data_types import GRUDatasetPartition
from ..gru_training_config import (
    GRU_CPU_WORKERS,
    GRU_MIN_BATCH_SIZE,
)
from .gru_sliding_window_dataset import ConcatSlidingWindowDataset, GRUBatch


def _collate_gru_samples(
    samples: GRUBatch | list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return vectorized batches directly and retain a safe legacy fallback."""
    # The custom concatenating dataset returns a complete batch from __getitems__.
    if isinstance(samples, GRUBatch):
        return samples.features, samples.targets
    # Older fetchers provide one sample tuple per index; their values stay unchanged.
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        default_collate(samples),
    )


def make_gru_DataLoader(
    partition: GRUDatasetPartition,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    """Combine ticker datasets into large, globally shuffled GRU batches."""
    # Keep ticker order stable before the optional global sampler shuffles fit rows.
    datasets = [
        partition[ticker][0]
        for ticker in sorted(partition)
        if len(partition[ticker][0]) > 0
    ]
    if not datasets:
        raise RuntimeError("Cannot build a GRU loader from an empty partition")

    # Reuse a small worker pool across epochs when training on CPU.
    worker_count = GRU_CPU_WORKERS if device.type == "cpu" else 0
    use_cuda = device.type == "cuda"
    return DataLoader(
        # Route global sampler indices through each ticker's vectorized batch fetch.
        ConcatSlidingWindowDataset(datasets),
        batch_size=max(batch_size, GRU_MIN_BATCH_SIZE),
        shuffle=shuffle,
        drop_last=False,
        num_workers=worker_count,
        persistent_workers=worker_count > 0,
        pin_memory=use_cuda,
        collate_fn=_collate_gru_samples,
    )
