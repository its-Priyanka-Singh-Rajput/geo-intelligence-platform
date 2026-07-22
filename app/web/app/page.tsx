"use client";

import dynamic from "next/dynamic";
import { useEffect, useState } from "react";
import {
  listRegions,
  getModelMetrics,
  type RegionSummary,
  type ModelMetrics,
} from "@/lib/api";
import RegionDetail from "@/components/RegionDetail";

const RegionMap = dynamic(() => import("@/components/RegionMap"), {
  ssr: false,
  loading: () => <div className="map-loading">Loading map…</div>,
});

export default function Home() {
  const [regions, setRegions] = useState<RegionSummary[]>([]);
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    listRegions()
      .then((rs) => {
        setRegions(rs);
        if (rs.length > 0) setSelectedId(rs[0].id);
      })
      .catch((e) => setLoadError(String(e)));
    getModelMetrics()
      .then(setMetrics)
      .catch(() => {
        /* metrics are optional for the UI to still function */
      });
  }, []);

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1>Geo Intelligence Platform</h1>
          <p className="subtitle">
            Satellite before/after change-detection dashboard — LEVIR-CD building-change
            patches scored by a locally-trained U-Net.
          </p>
        </div>
        {metrics && (
          <div className="global-metrics">
            <div>
              <span className="stat-label">Held-out test IoU</span>
              <span className="stat-value big">{metrics.held_out_test_iou.toFixed(3)}</span>
            </div>
            <div>
              <span className="stat-label">Held-out pixel acc.</span>
              <span className="stat-value big">
                {(metrics.held_out_test_pixel_accuracy * 100).toFixed(1)}%
              </span>
            </div>
            <div>
              <span className="stat-label">Test patches</span>
              <span className="stat-value big">{metrics.n_test}</span>
            </div>
          </div>
        )}
      </header>

      {loadError && (
        <div className="panel-error">
          Could not reach the API at the configured NEXT_PUBLIC_API_BASE ({loadError}). Is the
          FastAPI backend running?
        </div>
      )}

      <main className="app-main">
        <section className="map-pane">
          <RegionMap regions={regions} selectedId={selectedId} onSelect={setSelectedId} />
        </section>

        <aside className="side-pane">
          <div className="region-list">
            {regions.map((r) => (
              <button
                key={r.id}
                className={`region-item ${r.id === selectedId ? "active" : ""}`}
                onClick={() => setSelectedId(r.id)}
                type="button"
              >
                <span>{r.name}</span>
                <span className="region-item-iou">IoU {r.iou.toFixed(2)}</span>
              </button>
            ))}
          </div>

          {selectedId && <RegionDetail key={selectedId} regionId={selectedId} />}
        </aside>
      </main>
    </div>
  );
}
