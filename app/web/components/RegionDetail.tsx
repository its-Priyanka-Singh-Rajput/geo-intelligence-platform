"use client";

import { useEffect, useState } from "react";
import { getRegion, imageUrl, type RegionDetail as RegionDetailT } from "@/lib/api";

export default function RegionDetail({ regionId }: { regionId: string }) {
  const [detail, setDetail] = useState<RegionDetailT | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showGroundTruth, setShowGroundTruth] = useState(false);

  useEffect(() => {
    let cancelled = false;
    getRegion(regionId)
      .then((d) => {
        if (!cancelled) setDetail(d);
      })
      .catch((e) => {
        if (!cancelled) setError(String(e));
      });
    return () => {
      cancelled = true;
    };
  }, [regionId]);

  if (error) {
    return <div className="panel-error">Failed to load region: {error}</div>;
  }

  if (!detail) {
    return <div className="panel-loading">Loading region imagery…</div>;
  }

  const overlaySrc = showGroundTruth ? detail.images.overlay_gt : detail.images.overlay_pred;

  return (
    <div className="region-detail">
      <div className="region-detail-header">
        <h2>{detail.name}</h2>
        <div className="stat-row">
          <span className="stat">
            <span className="stat-label">IoU</span>
            <span className="stat-value">{detail.iou.toFixed(3)}</span>
          </span>
          <span className="stat">
            <span className="stat-label">Pixel accuracy</span>
            <span className="stat-value">{(detail.pixel_accuracy * 100).toFixed(1)}%</span>
          </span>
          <span className="stat">
            <span className="stat-label">Changed area (GT)</span>
            <span className="stat-value">{(detail.change_pixel_fraction_gt * 100).toFixed(1)}%</span>
          </span>
          <span className="stat">
            <span className="stat-label">Changed area (pred)</span>
            <span className="stat-value">{(detail.change_pixel_fraction_pred * 100).toFixed(1)}%</span>
          </span>
        </div>
      </div>

      <div className="image-grid">
        <figure>
          <img src={imageUrl(detail.images.before)} alt="Before" />
          <figcaption>Before</figcaption>
        </figure>
        <figure>
          <img src={imageUrl(detail.images.after)} alt="After" />
          <figcaption>After</figcaption>
        </figure>
        <figure>
          <img src={imageUrl(overlaySrc)} alt="Detected change overlay" />
          <figcaption>
            Change overlay ({showGroundTruth ? "ground truth" : "model prediction"})
          </figcaption>
        </figure>
      </div>

      <button
        className="toggle-btn"
        onClick={() => setShowGroundTruth((v) => !v)}
        type="button"
      >
        {showGroundTruth ? "Show model prediction" : "Show ground truth"}
      </button>
    </div>
  );
}
