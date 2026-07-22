# Architecture

## Overview

The platform has three layers that run independently:

1. **Offline training/analysis pipeline** (`src/geoint/`) — downloads the
   LEVIR-CD change-detection patches, trains a small U-Net to predict a
   binary change mask from a stacked before/after image pair, evaluates it
   on a held-out test split, and exports a fixed set of "analyzed regions"
   (before/after imagery, ground-truth mask, predicted mask, overlays,
   per-region IoU) as static files.
2. **API layer** (`app/api/`) — a FastAPI app that serves the exported
   region metadata/imagery and the global held-out test metrics. It does
   no on-request inference; everything is pre-computed by the training
   script so the demo is fast and reproducible.
3. **Web layer** (`app/web/`) — a Next.js app with a Leaflet map
   (`react-leaflet`). Each analyzed region is a marker; clicking a marker
   fetches that region's detail from the API and renders the before/after
   imagery with the change mask overlaid.

```mermaid
flowchart TD
    subgraph Offline["Offline pipeline (run once, src/geoint/)"]
        A[download_data.py<br/>HuggingFace parquet mirror of LEVIR-CD] --> B[dataset.py<br/>decode + train/val/test split]
        B --> C[train.py<br/>SmallUNet training loop]
        C --> D[models/unet_change.pt<br/>models/metrics.json]
        C --> E[Run inference on held-out<br/>test patches]
        E --> F[app/api/static/regions/*<br/>before / after / gt mask / pred mask / overlays]
        E --> G[app/api/static/regions.json<br/>per-region IoU + coordinates]
    end

    subgraph Backend["FastAPI (app/api/)"]
        H[GET /api/regions]
        I[GET /api/regions/{id}]
        J[GET /api/model-metrics]
        K[/static files/]
    end

    subgraph Frontend["Next.js + Leaflet (app/web/)"]
        L[Map with a marker per region]
        M[Region detail panel:<br/>before / after / change overlay]
    end

    D --> J
    F --> K
    G --> H
    G --> I
    H --> L
    L -- click marker --> M
    I --> M
    K --> M
```

## Why these choices

- **LEVIR-CD over a synthetic dataset.** A real, public, non-gated
  building-change-detection dataset (HuggingFace mirror of LEVIR-CD,
  cropped to 256x256 patches) downloads in seconds without auth, so there
  was no need to fall back to synthetic data. See the README for exactly
  which split was used and why.
- **A hand-built U-Net instead of `segmentation-models-pytorch`.** The
  task is small (6-channel input, binary 128x128 output) and a ~300-line
  dependency-free U-Net trains in a few minutes on a CPU. Avoiding the
  extra dependency keeps the environment easier to reproduce.
- **Pre-computed regions instead of live inference in the API.** The
  dashboard's job is to *show* real model output, not to demonstrate
  low-latency serving. Running inference once during training and
  serving static files keeps the API trivial and keeps the demo
  reproducible byte-for-byte between runs of the frontend.
- **FastAPI + Next.js split** mirrors a realistic production split
  between a model-serving/analytics backend and a client-facing mapping
  UI, and keeps the map (client-only, Leaflet needs `window`) cleanly
  separated from data-serving concerns.

## Data flow for one user click

1. Next.js loads `/api/regions` on mount and renders one Leaflet marker
   per region, colored by IoU (green = high agreement with ground truth,
   red = low).
2. User clicks a marker (or a row in the sidebar list).
3. Next.js calls `/api/regions/{id}`, which returns the region's
   metrics plus URLs to six PNGs served from `/static/regions/{id}/`.
4. The detail panel renders before/after side-by-side plus a toggleable
   overlay (model prediction vs. ground truth) so a user can visually
   audit where the model agrees or disagrees with the labeled change
   mask.

## At production scale

See the README's "At production scale" section for how this would change
under real satellite feeds, larger tiles, and multi-tenant traffic.
