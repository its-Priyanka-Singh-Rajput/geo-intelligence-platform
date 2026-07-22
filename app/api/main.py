"""FastAPI backend serving pre-computed change-detection results for a
handful of analyzed regions. Imagery and metrics are produced offline by
`src/geoint/train.py` (real U-Net inference on held-out LEVIR-CD test
patches) and simply served here as static files + JSON.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
REGIONS_JSON = STATIC_DIR / "regions.json"
METRICS_JSON = APP_DIR.parent.parent / "models" / "metrics.json"

app = FastAPI(
    title="Geo Intelligence Platform API",
    description="Satellite before/after change-detection results for sample regions.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _load_regions() -> list[dict]:
    if not REGIONS_JSON.exists():
        return []
    with open(REGIONS_JSON) as f:
        return json.load(f)


def _load_model_metrics() -> dict:
    if not METRICS_JSON.exists():
        return {}
    with open(METRICS_JSON) as f:
        return json.load(f)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/model-metrics")
def model_metrics() -> dict:
    """Global held-out test IoU / pixel accuracy from the real training run."""
    metrics = _load_model_metrics()
    if not metrics:
        raise HTTPException(status_code=404, detail="Model metrics not found. Run training first.")
    return metrics


@app.get("/api/regions")
def list_regions() -> list[dict]:
    """Summary list of analyzed regions for the map markers."""
    regions = _load_regions()
    return [
        {
            "id": r["id"],
            "name": r["name"],
            "lat": r["lat"],
            "lon": r["lon"],
            "iou": r["iou"],
            "pixel_accuracy": r["pixel_accuracy"],
            "change_pixel_fraction_gt": r["change_pixel_fraction_gt"],
        }
        for r in regions
    ]


@app.get("/api/regions/{region_id}")
def get_region(region_id: str) -> dict:
    """Full detail for one region: image URLs + metrics."""
    regions = _load_regions()
    match = next((r for r in regions if r["id"] == region_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Unknown region '{region_id}'")

    base = f"/static/regions/{region_id}"
    return {
        **match,
        "images": {
            "before": f"{base}/before.png",
            "after": f"{base}/after.png",
            "mask_gt": f"{base}/mask_gt.png",
            "mask_pred": f"{base}/mask_pred.png",
            "overlay_gt": f"{base}/overlay_gt.png",
            "overlay_pred": f"{base}/overlay_pred.png",
        },
    }
