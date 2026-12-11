"""Map session-safe GRU windows to individual or vectorized samples."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from ..gru_training_config import GRU_DEFAULT_SEQUENCE_LENGTH
from .gru_sequence_builder import (
    valid_window_starts,
)


@dataclass(frozen=True)
class GRUBatch:
    """Carry one vectorized batch through DataLoader without per-row collation."""

    features: torch.Tensor
    targets: torch.Tensor


class SlidingWindowDataset(Dataset):
    """Generate labeled, same-session GRU windows from ticker feature arrays."""

    def __init__(
        self,
        features_np: np.ndarray | torch.Tensor,
        targets_np: np.ndarray,
        session_dates_np: np.ndarray,
        sequence_length: int = GRU_DEFAULT_SEQUENCE_LENGTH,
        valid_starts: np.ndarray | None = None,
        stride: int = 1,
    ):
        """Prepare labeled endpoints and apply an optional fit-only stride."""
        # Reuse cached float32 inputs where possible to avoid copying ticker features.
        self.features = (
            features_np
            if isinstance(features_np, torch.Tensor)
            else torch.tensor(features_np, dtype=torch.float32)
        )
        self.targets = torch.tensor(targets_np, dtype=torch.float32)
        self.seq_len = sequence_length
        if stride < 1:
            raise ValueError("stride must be at least 1")
        if len(session_dates_np) != len(self.features):
            raise ValueError("session dates must align with feature rows")

        # Reuse session-safe starts when the trainer already cached them.
        window_starts = (
            valid_window_starts(session_dates_np, sequence_length)
            if valid_starts is None
            else valid_starts
        )
        target_indices = window_starts + sequence_length - 1
        labeled_windows = np.isfinite(targets_np[target_indices])
        eligible_starts = window_starts[labeled_windows]

        # Subsample fit endpoints while preserving every validation and forecast endpoint.
        self.window_starts = (
            eligible_starts[::stride] if stride > 1 else eligible_starts
        )
        # Resolve class indices once so workers do not recast labels for every batch.
        self.target_indices = self.window_starts + self.seq_len - 1
        self.encoded_targets = (
            self.targets[torch.as_tensor(self.target_indices, dtype=torch.long)].to(
                torch.long
            )
            + 1
        )

    def class_counts(self) -> dict[int, int]:
        """Count label classes represented by this dataset's sequences."""
        labels = self.encoded_targets.numpy()
        counts = np.bincount(labels, minlength=3)
        return {-1: int(counts[0]), 0: int(counts[1]), 1: int(counts[2])}

    def __len__(self) -> int:
        """Return the number of labeled sequence endpoints in this partition."""
        return len(self.window_starts)

    def __getitem__(self, idx: int):
        """Return one feature window and its pre-encoded three-class target."""
        # A sequence ends at the target row and never crosses a session boundary.
        start_idx = int(self.window_starts[idx])
        # Return the pre-encoded class index with its original time-series window.
        return (
            self.features[start_idx : start_idx + self.seq_len],
            self.encoded_targets[idx],
        )

    def __getitems__(self, indices: list[int]) -> GRUBatch:
        """Gather a requested minibatch with one tensor index operation."""
        # Preserve sampler order while forming session-safe feature row indices.
        selected_starts = self.window_starts[np.asarray(indices, dtype=np.int64)]
        start_tensor = torch.as_tensor(selected_starts, dtype=torch.long)
        offsets = torch.arange(self.seq_len, dtype=torch.long)
        feature_indices = start_tensor.unsqueeze(1) + offsets.unsqueeze(0)
        batch_features = self.features[feature_indices]
        batch_targets = self.encoded_targets[torch.as_tensor(indices, dtype=torch.long)]
        return GRUBatch(batch_features, batch_targets)


class ConcatSlidingWindowDataset(Dataset):
    """Combine multiple SlidingWindowDatasets while preserving vectorized __getitems__."""

    def __init__(self, datasets: list[SlidingWindowDataset]):
        """Index ticker datasets as one map-style dataset."""
        # Reject an empty collection because no global index could be resolved.
        if not datasets:
            raise ValueError("datasets must not be empty")
        self.datasets = datasets
        # Cumulative lengths map global sampler indices back to ticker-local indices.
        lengths = np.asarray([len(ds) for ds in datasets], dtype=np.int64)
        self.cumulative_sizes = np.cumsum(lengths)

    def __len__(self) -> int:
        """Return the combined number of windows across all ticker datasets."""
        return int(self.cumulative_sizes[-1])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Fetch one window by translating its global index to a ticker index."""
        # Normalize Python-style negative indices before locating the child dataset.
        if idx < 0:
            if -idx > len(self):
                raise ValueError(
                    "absolute value of index should not exceed dataset length"
                )
            idx += len(self)
        # Use cumulative sizes to find the ticker and its local sample offset.
        dataset_idx = int(np.searchsorted(self.cumulative_sizes, idx, side="right"))
        sample_idx = (
            idx
            if dataset_idx == 0
            else idx - int(self.cumulative_sizes[dataset_idx - 1])
        )
        return self.datasets[dataset_idx][sample_idx]

    def __getitems__(self, indices: list[int]) -> GRUBatch:
        """Fetch a sampler batch in ticker groups and restore its original order."""
        # Resolve each global sample index to the ticker dataset that owns it.
        indices_arr = np.asarray(indices, dtype=np.int64)
        dataset_indices = np.searchsorted(
            self.cumulative_sizes, indices_arr, side="right"
        )

        # Sequential batches can concatenate ticker-local batches without scattering.
        if np.all(dataset_indices[:-1] <= dataset_indices[1:]):
            feature_chunks: list[torch.Tensor] = []
            target_chunks: list[torch.Tensor] = []
            unique_ds, split_points = np.unique(dataset_indices, return_index=True)
            grouped_indices = np.split(indices_arr, split_points[1:])

            for ds_idx, global_group in zip(unique_ds, grouped_indices):
                offset = 0 if ds_idx == 0 else int(self.cumulative_sizes[ds_idx - 1])
                batch = self.datasets[int(ds_idx)].__getitems__(
                    (global_group - offset).tolist()
                )
                feature_chunks.append(batch.features)
                target_chunks.append(batch.targets)

            return GRUBatch(
                features=torch.cat(feature_chunks, dim=0),
                targets=torch.cat(target_chunks, dim=0),
            )

        # For shuffled batches, gather by ticker and scatter samples to sampler positions.
        batch_size = len(indices_arr)
        seq_len = self.datasets[0].seq_len
        num_features = self.datasets[0].features.shape[1]

        batch_features = torch.empty(
            (batch_size, seq_len, num_features), dtype=torch.float32
        )
        batch_targets = torch.empty((batch_size,), dtype=torch.long)

        for ds_idx in np.unique(dataset_indices):
            ds_idx_int = int(ds_idx)
            mask = dataset_indices == ds_idx_int
            offset = (
                0 if ds_idx_int == 0 else int(self.cumulative_sizes[ds_idx_int - 1])
            )
            local_indices = (indices_arr[mask] - offset).tolist()

            sub_batch = self.datasets[ds_idx_int].__getitems__(local_indices)
            pos_tensor = torch.as_tensor(np.flatnonzero(mask), dtype=torch.long)
            batch_features[pos_tensor] = sub_batch.features
            batch_targets[pos_tensor] = sub_batch.targets

        return GRUBatch(features=batch_features, targets=batch_targets)
