import numpy as np
import pytest

from src.geoint.dataset import (
    ChangeDetectionDataset,
    RAW_PARQUET,
    decode_sample,
    load_raw_frame,
    split_indices,
)

requires_data = pytest.mark.skipif(
    not RAW_PARQUET.exists(), reason="raw LEVIR-CD parquet not downloaded"
)


def test_split_indices_are_disjoint_and_cover_all():
    train, val, test = split_indices(100, seed=1)
    all_idx = np.concatenate([train, val, test])
    assert len(all_idx) == 100
    assert len(set(all_idx.tolist())) == 100  # no duplicates


def test_split_indices_deterministic():
    a1, a2, a3 = split_indices(200, seed=7)
    b1, b2, b3 = split_indices(200, seed=7)
    assert np.array_equal(a1, b1)
    assert np.array_equal(a2, b2)
    assert np.array_equal(a3, b3)


def test_split_indices_roughly_matches_fractions():
    train, val, test = split_indices(1000, seed=42, train_frac=0.7, val_frac=0.15)
    assert len(train) == 700
    assert len(val) == 150
    assert len(test) == 150


@requires_data
def test_decode_sample_shapes():
    frame = load_raw_frame()
    row = frame.iloc[0]
    sample = decode_sample(row, size=128)
    assert sample.before.shape == (128, 128, 3)
    assert sample.after.shape == (128, 128, 3)
    assert sample.mask.shape == (128, 128)
    assert set(np.unique(sample.mask).tolist()) <= {0, 1}


@requires_data
def test_change_detection_dataset_getitem():
    frame = load_raw_frame()
    idx = np.arange(4)
    ds = ChangeDetectionDataset(frame, idx, size=64)
    assert len(ds) == 4
    stacked, mask = ds[0]
    assert stacked.shape == (6, 64, 64)
    assert mask.shape == (1, 64, 64)
    assert stacked.min() >= 0.0 and stacked.max() <= 1.0
