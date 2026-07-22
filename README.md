# Geo Intelligence Platform

Satellite-imagery change detection served as a map-based dashboard: pick a
region on a map, see the "before" and "after" satellite tile side-by-side,
and see where a trained model thinks something changed.

## 1. Problem statement

Environmental agencies, urban planners, insurers, and disaster-response
teams routinely need to answer "what changed here between two dates?" over
large areas of satellite imagery — new construction, cleared vegetation,
flood extent, storm damage — faster than a human analyst can review every
tile by eye. A **change-detection model** that takes a co-registered
before/after image pair and outputs a pixel-level change mask lets an
analyst triage thousands of tiles down to the handful that actually
changed.

**Target industry user:** a GIS/remote-sensing analyst at an urban-planning
department or an environmental-monitoring NGO, who wants a first-pass
change map to prioritize field verification, rather than reviewing raw
imagery tile-by-tile.

This project builds that pipeline end-to-end on a real (if small) public
change-detection dataset: a U-Net trained to predict a binary change mask
from a before/after image pair, evaluated with IoU and pixel accuracy on a
held-out test split, and served through a map dashboard.

## 2. Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline pipeline (src/geoint/)"]
        A[download_data.py<br/>LEVIR-CD parquet mirror] --> B[dataset.py<br/>decode + split]
        B --> C[train.py<br/>SmallUNet training]
        C --> D[models/metrics.json<br/>held-out IoU / pixel acc]
        C --> E[Inference on held-out<br/>test patches]
        E --> F[app/api/static/regions/*<br/>before/after/mask/overlay PNGs]
        E --> G[app/api/static/regions.json]
    end

    subgraph Backend["FastAPI (app/api/)"]
        H[GET /api/regions]
        I[GET /api/regions/id]
        J[GET /api/model-metrics]
    end

    subgraph Frontend["Next.js + Leaflet (app/web/)"]
        L[Map marker per region]
        M[Before / after / change-overlay panel]
    end

    D --> J
    G --> H
    G --> I
    F --> M
    H --> L
    L -- click --> M
    I --> M
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full data-flow
write-up and the reasoning behind each design choice.

## 3. Tech stack

| Layer | Choice | Why |
|---|---|---|
| Change-detection model | Hand-built U-Net (plain PyTorch, ~300 lines) | Small task (6-channel in, 1-channel out); avoids an extra dependency (`segmentation-models-pytorch`) for a model this size |
| Training | PyTorch 2.x, CPU | No GPU required; 20 epochs finish in a few minutes on a laptop |
| Dataset | LEVIR-CD building change-detection patches (real, public) | See §6 for exactly which split and why |
| Backend API | FastAPI + Uvicorn | Serves pre-computed region results + static imagery |
| Frontend | Next.js 16 (App Router) + TypeScript | Client-rendered map dashboard |
| Map | `react-leaflet` + Leaflet + OpenStreetMap tiles | No API key required, works offline-friendly |
| Tests | pytest + FastAPI `TestClient` | Real unit + integration tests, no mocks of the model itself |

## 4. At production scale

This demo trains on 1,024 cropped 256x256 patches from one small public
mirror and serves six pre-computed regions as static files. A production
system would differ in a few concrete ways:

- **Tiling and re-projection.** Real satellite scenes (Sentinel-2, Planet,
  etc.) are huge (thousands of pixels per side) and arrive in different
  projections/resolutions per pass. Production would tile scenes on a
  fixed grid (e.g. a slippy-map tile scheme), reproject/co-register
  before/after pairs, and run inference per-tile with overlap-and-stitch
  rather than assuming pre-cropped, pre-aligned 256x256 patches.
- **On-demand inference, not pre-computed regions.** The API here serves
  static files because the demo's job is to show real model output for a
  fixed set of regions. At scale, the backend would run batched GPU
  inference on newly-ingested imagery (e.g. triggered by a new Sentinel-2
  pass over an AOI) and cache results per tile/date-pair, invalidating
  when a new pass arrives.
- **A larger, more diverse model and training set.** LEVIR-CD is
  buildings-only, Texas-only, optical-only. A production system covering
  deforestation, flooding, or general land-use change would train on
  multiple change types and geographies (e.g. combining LEVIR-CD, OSCD,
  and a Sentinel-2 time-series corpus), likely with a larger backbone
  (ResNet/Swin encoder) and multi-class rather than binary output.
- **Cloud/shadow masking and multi-temporal stacks.** Real optical
  imagery has clouds; production pipelines mask them (or use SAR, which
  penetrates cloud cover) and often use more than two time steps to
  distinguish real change from transient noise (e.g. a parked truck).
- **Human-in-the-loop review queue.** Rather than a flat map, an ops
  team would triage a ranked queue of high-confidence changes, with
  feedback captured to retrain the model (active learning).
- **Serving infrastructure.** Static-file serving would become a tile
  server (e.g. `titiler`/COG-backed) with the change mask rendered as a
  dynamic raster layer, and the API would need auth, rate limiting, and
  per-tenant AOI access control.

## 5. Setup & run (tested)

### Prerequisites

- Python 3.11 (`/opt/homebrew/bin/python3.11` on this machine — **not**
  the system `python3`)
- Node.js 20+ / npm

### 5.1 Python environment

```bash
cd 15-geo-intelligence-platform
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate

# CPU-only PyTorch build (much smaller/faster to install than the default index)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 5.2 Get the data and train the model

```bash
python -m src.geoint.download_data   # fetches data/raw/val.parquet (~33MB, real LEVIR-CD patches)
python -m src.geoint.train           # trains SmallUNet, writes models/, app/api/static/
```

This writes:

- `models/unet_change.pt` — trained weights
- `models/metrics.json` — real held-out test IoU / pixel accuracy (§6)
- `app/api/static/regions/` and `regions.json` — six analyzed regions
  (before/after/ground-truth-mask/predicted-mask/overlays) for the
  dashboard, picked from the held-out **test** split.

### 5.3 Run the tests

```bash
python -m pytest tests/ -v
```

### 5.4 Run the backend

```bash
source .venv/bin/activate
uvicorn app.api.main:app --reload --port 8000
# -> http://localhost:8000/api/health
```

### 5.5 Run the frontend

```bash
cd app/web
npm install
npm run dev
# -> http://localhost:3000
```

Open `http://localhost:3000`, the map loads six markers over Texas
(colored by IoU), and clicking a marker (or the sidebar list) loads that
region's real before/after imagery with the model's predicted change mask
overlaid, with a toggle to compare against the ground-truth mask.

## 6. Real results

**Dataset used:** [`ericyu/LEVIRCD_Cropped_256`](https://huggingface.co/datasets/ericyu/LEVIRCD_Cropped_256)
on HuggingFace — a public, non-gated mirror of **LEVIR-CD**, a real
building change-detection dataset built from Google Earth optical imagery
of 20 regions in Texas, imaged 5-14 years apart, cropped into 256x256
patches (this project only used the `val` shard: 1,024 pairs / ~33MB, to
keep the download small — no synthetic data was needed since a real
dataset downloaded reliably without auth).

- Downsized to 128x128 for CPU training speed.
- Split deterministically (seed 42) into 70% train / 15% val / 15% test
  — 716 / 153 / 155 pairs.
- Model: hand-built U-Net, base width 16, ~1.9M parameters, 6-channel
  input (stacked before+after RGB), trained 20 epochs, batch size 16,
  Adam (lr 1e-3), BCE + Dice loss.

**Held-out test set results** (155 pairs, never seen during training or
model selection):

| Metric | Value |
|---|---|
| IoU (change class) | **0.680** |
| Pixel accuracy | **97.7%** |
| Training time | 1232s (~20.5 min) on a CPU, 20 epochs |

Validation IoU across training (val split, 153 pairs) climbed unevenly
from 0.042 (epoch 1) to a peak of 0.741 (epoch 9), settling around
0.65–0.71 by epoch 20 — visible batch-to-batch noise is expected with a
~1.9M-parameter model and only 716 training pairs. The six dashboard
regions span the resulting range of real per-patch difficulty, from
IoU 0.95 (large, unambiguous new-construction footprint) down to IoU 0.40
(a two-pixel-wide sliver of change the model partially misses) — picked
deliberately from patches that contain *some* ground-truth change, since
roughly 56% of test patches have none at all and would trivially score a
perfect IoU of 1.0 without saying anything about the model.

Numbers come straight from `models/metrics.json`, written by
`src/geoint/train.py` at the end of the training run above — nothing here
is hand-tuned or cherry-picked after the fact.

**Honest caveat:** LEVIR-CD changes are dominated by *new buildings*
appearing between two dates, and roughly 63% of validation patches have
essentially no change (background-dominated). A model that under-predicts
change will still score a high pixel accuracy on this data; IoU on the
changed class is the more meaningful number here, and it is reported
directly above rather than accuracy alone.

## 7. Screenshot

This README ships without a screenshot image. To capture one: run the
backend and frontend as in §5.4/5.5, open `http://localhost:3000`, click a
region marker on the map so the before/after/change-overlay panel is
populated, and save a screenshot into `docs/screenshot.png` (referenced
here once added: `![dashboard](docs/screenshot.png)`).
