"""Loading and splitting the LEVIR-CD building change-detection patches.

The raw data lives in ``data/raw/val.parquet`` -- a HuggingFace mirror
(``ericyu/LEVIRCD_Cropped_256``) of the LEVIR-CD dataset, cropped into
256x256 patches. Each row holds a pre-event image, a post-event image
(both RGB, Google Earth optical imagery) and a binary change mask
(255 = changed, 0 = unchanged), covering 20 regions in Texas imaged
between 2002 and 2020.

We only ship the ``val`` split (1024 pairs, ~33MB) rather than the full
train+test+val (~395MB) because that is enough to train a small model
and hold out a real test set on a laptop CPU in a few minutes, without
requiring a large download.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

RAW_PARQUET = Path(__file__).resolve().parents[2] / "data" / "raw" / "val.parquet"
IMAGE_SIZE = 128  # downsized from the native 256x256 for fast CPU training


def _decode(cell: dict) -> Image.Image:
    return Image.open(io.BytesIO(cell["bytes"]))


@dataclass
class Sample:
    before: np.ndarray  # HxWx3 uint8
    after: np.ndarray  # HxWx3 uint8
    mask: np.ndarray  # HxW uint8, {0,1}


def load_raw_frame(parquet_path: Path = RAW_PARQUET) -> pd.DataFrame:
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"{parquet_path} not found. Run `python -m src.geoint.download_data` first."
        )
    return pd.read_parquet(parquet_path)


def decode_sample(row: pd.Series, size: int = IMAGE_SIZE) -> Sample:
    before = _decode(row["imageA"]).convert("RGB").resize((size, size), Image.BILINEAR)
    after = _decode(row["imageB"]).convert("RGB").resize((size, size), Image.BILINEAR)
    mask = _decode(row["label"]).convert("L").resize((size, size), Image.NEAREST)

    before_arr = np.array(before, dtype=np.uint8)
    after_arr = np.array(after, dtype=np.uint8)
    mask_arr = (np.array(mask, dtype=np.uint8) > 0).astype(np.uint8)
    return Sample(before=before_arr, after=after_arr, mask=mask_arr)


def split_indices(n: int, seed: int = 42, train_frac: float = 0.70, val_frac: float = 0.15):
    """Deterministic train/val/test index split."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]
    return train_idx, val_idx, test_idx


class ChangeDetectionDataset(Dataset):
    """Torch dataset yielding (6xHxW stacked before/after tensor, 1xHxW mask)."""

    def __init__(self, frame: pd.DataFrame, indices: np.ndarray, size: int = IMAGE_SIZE):
        self.frame = frame
        self.indices = indices
        self.size = size

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        row = self.frame.iloc[self.indices[i]]
        sample = decode_sample(row, size=self.size)

        before = torch.from_numpy(sample.before).permute(2, 0, 1).float() / 255.0
        after = torch.from_numpy(sample.after).permute(2, 0, 1).float() / 255.0
        stacked = torch.cat([before, after], dim=0)  # 6xHxW

        mask = torch.from_numpy(sample.mask).unsqueeze(0).float()  # 1xHxW
        return stacked, mask
