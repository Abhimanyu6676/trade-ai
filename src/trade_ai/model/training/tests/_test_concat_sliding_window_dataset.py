from time import perf_counter

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from trade_ai.model.training.train_gru.concat_sliding_window_dataset import (
    ConcatSlidingWindowDataset,
)
from trade_ai.model.training.train_gru.helper import (
    _collate_gru_samples,
)
from trade_ai.model.training.train_gru.sliding_window_dataset import (
    GRUBatch,
    SlidingWindowDataset,
)


def _make_dummy_ticker_dataset(
    num_rows: int,
    num_features: int,
    seq_len: int,
    seed: int,
) -> SlidingWindowDataset:
    rng = np.random.default_rng(seed)
    features = rng.standard_normal((num_rows, num_features)).astype(np.float32)

    targets = rng.choice(
        [-1.0, 0.0, 1.0, np.nan], size=num_rows, p=[0.3, 0.3, 0.3, 0.1]
    ).astype(np.float32)
    session_dates = np.arange(num_rows) // 375

    return SlidingWindowDataset(
        features_np=features,
        targets_np=targets,
        session_dates_np=session_dates,
        sequence_length=seq_len,
        stride=1,
    )


def run_benchmark_and_verify(shuffle: bool) -> None:
    seq_len = 30
    num_features = 24
    batch_size = 2048

    datasets = [
        _make_dummy_ticker_dataset(
            num_rows=55_000, num_features=num_features, seq_len=seq_len, seed=10 + i
        )
        for i in range(5)
    ]

    ref_dataset = ConcatDataset(datasets)
    fast_dataset = ConcatSlidingWindowDataset(datasets)

    assert len(ref_dataset) == len(fast_dataset)

    raw_batch = fast_dataset.__getitems__(list(range(10)))
    assert isinstance(raw_batch, GRUBatch)

    # 1. Benchmark ConcatDataset
    torch.manual_seed(12345)
    ref_loader = DataLoader(
        ref_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=_collate_gru_samples,
    )
    t0 = perf_counter()
    ref_batches = list(ref_loader)
    ref_elapsed = perf_counter() - t0

    # 2. Benchmark ConcatSlidingWindowDataset
    torch.manual_seed(12345)
    fast_loader = DataLoader(
        fast_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=_collate_gru_samples,
    )
    t0 = perf_counter()
    fast_batches = list(fast_loader)
    fast_elapsed = perf_counter() - t0

    speedup = ref_elapsed / fast_elapsed if fast_elapsed > 0 else float("inf")
    print(
        f"[shuffle={shuffle} | sequences={len(fast_dataset):,} | batch_size={batch_size}] "
        f"ConcatDataset: {ref_elapsed:.4f}s vs ConcatSlidingWindowDataset: {fast_elapsed:.4f}s "
        f"({speedup:.2f}x speedup)"
    )

    # 3. Bit-for-Bit Correctness Assertions
    assert len(ref_batches) == len(fast_batches)
    for (ref_x, ref_y), (fast_x, fast_y) in zip(ref_batches, fast_batches):
        assert ref_x.dtype == fast_x.dtype == torch.float32
        assert ref_y.dtype == fast_y.dtype == torch.long
        assert ref_x.shape == fast_x.shape
        assert ref_y.shape == fast_y.shape
        assert torch.equal(ref_x, fast_x), "Feature tensors differ!"
        assert torch.equal(ref_y, fast_y), "Target tensors differ!"


if __name__ == "__main__":
    run_benchmark_and_verify(shuffle=False)
    run_benchmark_and_verify(shuffle=True)
    print("All bit-for-bit assertions passed!")

# use this test to compare one by one batching `ConcatDataset` vs `ConcatSlidingWindowDataset` for in-build batching

# run command to test
# ```uv run python -m trade_ai.model.training.tests._test_concat_sliding_window_dataset```
