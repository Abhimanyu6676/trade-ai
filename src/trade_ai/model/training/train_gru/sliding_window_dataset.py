"""Map session-safe GRU windows to individual or vectorized samples."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .gru_sequence_builder import (
    DEFAULT_SEQUENCE_LENGTH,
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
        sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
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
