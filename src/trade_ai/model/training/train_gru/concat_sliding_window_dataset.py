import numpy as np
import torch
from torch.utils.data import Dataset

from .sliding_window_dataset import GRUBatch, SlidingWindowDataset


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
