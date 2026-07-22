"""Rebuild the dashboard's region imagery/metadata from an already-trained
checkpoint, without retraining. Useful after tweaking which held-out test
patches get exported for the map dashboard.

Run with: python -m src.geoint.rebuild_regions
"""

from __future__ import annotations

import torch

from .dataset import load_raw_frame, split_indices
from .model import SmallUNet
from .train import MODELS_DIR, SEED, build_regions, set_seed


def main() -> None:
    set_seed(SEED)
    frame = load_raw_frame()
    _, _, test_idx = split_indices(len(frame))

    device = torch.device("cpu")
    model = SmallUNet(in_channels=6, base=16).to(device)
    state = torch.load(MODELS_DIR / "unet_change.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()

    build_regions(model, frame, test_idx, device)


if __name__ == "__main__":
    main()
