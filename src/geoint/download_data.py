"""Download the real LEVIR-CD (cropped 256x256) validation split.

Source: https://huggingface.co/datasets/ericyu/LEVIRCD_Cropped_256
A public, non-gated HuggingFace mirror of LEVIR-CD -- a building
change-detection dataset built from Google Earth optical imagery of
20 regions in Texas, imaged 5-14 years apart. No auth/token required.

We only fetch the `val` parquet shard (~33MB, 1024 pairs) instead of
the full train+test+val (~395MB) to keep the download small and fast
while still giving us a real held-out test set to train and evaluate on.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

URL = (
    "https://huggingface.co/datasets/ericyu/LEVIRCD_Cropped_256/resolve/main/"
    "data/val-00000-of-00001-d09d88a7419f2427.parquet"
)

DEST = Path(__file__).resolve().parents[2] / "data" / "raw" / "val.parquet"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 1_000_000:
        print(f"Already downloaded: {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"Downloading {URL} -> {DEST}")
    urllib.request.urlretrieve(URL, DEST)
    print(f"Done: {DEST.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
