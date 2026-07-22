"""Train the SmallUNet change-detection model on LEVIR-CD patches,
evaluate on a held-out test split, and export:

  - models/unet_change.pt             (trained weights)
  - models/metrics.json               (real IoU / pixel accuracy)
  - app/api/static/regions/*          (before/after/gt/pred PNGs for the dashboard)
  - app/api/static/regions.json       (region metadata incl. per-region IoU)

Run with:  python -m src.geoint.train
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .dataset import ChangeDetectionDataset, IMAGE_SIZE, load_raw_frame, split_indices
from .metrics import batch_iou_accuracy, dice_loss
from .model import SmallUNet

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
STATIC_DIR = ROOT / "app" / "api" / "static"
REGIONS_DIR = STATIC_DIR / "regions"

# Approximate demo coordinates spread across the LEVIR-CD Texas coverage
# area. The dataset does not publish exact per-patch geocoordinates, so
# these are illustrative marker positions (documented in the README).
REGION_COORDS = [
    {"name": "Austin Metro - Tract A", "lat": 30.2672, "lon": -97.7431},
    {"name": "Houston Suburb - Tract B", "lat": 29.7604, "lon": -95.3698},
    {"name": "Dallas-Fort Worth - Tract C", "lat": 32.7767, "lon": -96.7970},
    {"name": "San Antonio Fringe - Tract D", "lat": 29.4241, "lon": -98.4936},
    {"name": "El Paso Corridor - Tract E", "lat": 31.7619, "lon": -106.4850},
    {"name": "Lubbock Expansion - Tract F", "lat": 33.5779, "lon": -101.8552},
]

SEED = 42
EPOCHS = 20
BATCH_SIZE = 16
LR = 1e-3


def set_seed(seed: int = SEED) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def to_png(arr: np.ndarray, path: Path) -> None:
    Image.fromarray(arr).save(path)


def overlay_mask(before_rgb: np.ndarray, mask: np.ndarray, color=(255, 0, 64)) -> np.ndarray:
    """Red-ish overlay of a binary mask on top of an RGB image."""
    out = before_rgb.copy()
    alpha = 0.55
    m = mask.astype(bool)
    for c in range(3):
        out[..., c] = np.where(m, (1 - alpha) * out[..., c] + alpha * color[c], out[..., c])
    return out.astype(np.uint8)


def main() -> None:
    set_seed()
    MODELS_DIR.mkdir(exist_ok=True)
    REGIONS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading LEVIR-CD parquet ...")
    frame = load_raw_frame()
    n = len(frame)
    train_idx, val_idx, test_idx = split_indices(n)
    print(f"Total pairs: {n} | train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    train_ds = ChangeDetectionDataset(frame, train_idx)
    val_ds = ChangeDetectionDataset(frame, val_idx)
    test_ds = ChangeDetectionDataset(frame, test_idx)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    device = torch.device("cpu")
    model = SmallUNet(in_channels=6, base=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    bce = torch.nn.BCEWithLogitsLoss()

    history = []
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = bce(logits, y) + dice_loss(logits, y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_ious, val_accs = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                iou, acc = batch_iou_accuracy(logits, y)
                val_ious.append(iou)
                val_accs.append(acc)

        msg = (
            f"epoch {epoch:02d}/{EPOCHS} | train_loss={np.mean(train_losses):.4f} "
            f"| val_iou={np.mean(val_ious):.4f} | val_acc={np.mean(val_accs):.4f}"
        )
        print(msg)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "val_iou": float(np.mean(val_ious)),
                "val_acc": float(np.mean(val_accs)),
            }
        )

    elapsed = time.time() - t0
    print(f"Training done in {elapsed:.1f}s")

    # Final held-out TEST evaluation (never touched during training/val).
    model.eval()
    test_ious, test_accs = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            iou, acc = batch_iou_accuracy(logits, y)
            test_ious.append(iou)
            test_accs.append(acc)
    test_iou = float(np.mean(test_ious))
    test_acc = float(np.mean(test_accs))
    print(f"HELD-OUT TEST | iou={test_iou:.4f} | pixel_acc={test_acc:.4f}")

    torch.save(model.state_dict(), MODELS_DIR / "unet_change.pt")

    metrics = {
        "dataset": "LEVIR-CD (ericyu/LEVIRCD_Cropped_256 HuggingFace mirror, val split only)",
        "n_total_pairs": n,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
        "image_size": IMAGE_SIZE,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "train_seconds": round(elapsed, 1),
        "held_out_test_iou": test_iou,
        "held_out_test_pixel_accuracy": test_acc,
        "history": history,
    }
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Wrote {MODELS_DIR / 'metrics.json'}")

    # ---- Build the dashboard region set ----
    build_regions(model, frame, test_idx, device)


def build_regions(model, frame, test_idx, device) -> None:
    """Pick a handful of held-out test patches (mixing high and low change
    amounts) and export before/after/gt/pred imagery + per-region IoU for
    the map dashboard."""
    print("Building dashboard regions from held-out test split ...")
    from .dataset import decode_sample

    # Rank test patches by amount of ground-truth change so we can pick a
    # mix of "clear change" and "little/no change" examples.
    change_fracs = []
    for idx in test_idx:
        row = frame.iloc[idx]
        sample = decode_sample(row)
        change_fracs.append((idx, sample.mask.mean()))

    # LEVIR-CD test patches are heavily skewed towards "nothing changed"
    # (~56% of this test split has zero change pixels). Restricting the
    # dashboard picks to patches that actually contain *some* ground-truth
    # change means every region is a meaningful visual example rather than
    # a handful of trivial empty-vs-empty comparisons.
    changed = sorted([t for t in change_fracs if t[1] > 0], key=lambda t: t[1], reverse=True)

    n_regions = len(REGION_COORDS)
    picks = []
    for i in range(n_regions):
        pos = round(i * (len(changed) - 1) / (n_regions - 1))
        picks.append(changed[pos][0])

    regions_meta = []
    model.eval()
    with torch.no_grad():
        for i, idx in enumerate(picks):
            row = frame.iloc[idx]
            sample = decode_sample(row)

            before_t = torch.from_numpy(sample.before).permute(2, 0, 1).float() / 255.0
            after_t = torch.from_numpy(sample.after).permute(2, 0, 1).float() / 255.0
            x = torch.cat([before_t, after_t], dim=0).unsqueeze(0).to(device)
            logits = model(x)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            pred_mask = (prob > 0.5).astype(np.uint8)

            gt_mask = sample.mask
            iou, acc = batch_iou_accuracy(logits, torch.from_numpy(gt_mask).float().unsqueeze(0).unsqueeze(0))

            region_id = f"region-{i+1:02d}"
            region_dir = REGIONS_DIR / region_id
            region_dir.mkdir(parents=True, exist_ok=True)

            to_png(sample.before, region_dir / "before.png")
            to_png(sample.after, region_dir / "after.png")
            to_png((gt_mask * 255).astype(np.uint8), region_dir / "mask_gt.png")
            to_png((pred_mask * 255).astype(np.uint8), region_dir / "mask_pred.png")
            to_png(overlay_mask(sample.after, pred_mask), region_dir / "overlay_pred.png")
            to_png(overlay_mask(sample.after, gt_mask), region_dir / "overlay_gt.png")

            coord = REGION_COORDS[i]
            regions_meta.append(
                {
                    "id": region_id,
                    "name": coord["name"],
                    "lat": coord["lat"],
                    "lon": coord["lon"],
                    "dataset_row_index": int(idx),
                    "change_pixel_fraction_gt": float(gt_mask.mean()),
                    "change_pixel_fraction_pred": float(pred_mask.mean()),
                    "iou": float(iou),
                    "pixel_accuracy": float(acc),
                }
            )
            print(f"  {region_id}: {coord['name']} | iou={iou:.3f} acc={acc:.3f}")

    with open(STATIC_DIR / "regions.json", "w") as f:
        json.dump(regions_meta, f, indent=2)
    print(f"Wrote {STATIC_DIR / 'regions.json'} with {len(regions_meta)} regions")


if __name__ == "__main__":
    main()
