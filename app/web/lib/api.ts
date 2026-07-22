export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

export interface RegionSummary {
  id: string;
  name: string;
  lat: number;
  lon: number;
  iou: number;
  pixel_accuracy: number;
  change_pixel_fraction_gt: number;
}

export interface RegionDetail extends RegionSummary {
  dataset_row_index: number;
  change_pixel_fraction_pred: number;
  images: {
    before: string;
    after: string;
    mask_gt: string;
    mask_pred: string;
    overlay_gt: string;
    overlay_pred: string;
  };
}

export interface ModelMetrics {
  dataset: string;
  n_total_pairs: number;
  n_train: number;
  n_val: number;
  n_test: number;
  image_size: number;
  epochs: number;
  held_out_test_iou: number;
  held_out_test_pixel_accuracy: number;
  train_seconds: number;
}

async function getJSON<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Request to ${path} failed: ${res.status}`);
  }
  return res.json();
}

export function listRegions(): Promise<RegionSummary[]> {
  return getJSON<RegionSummary[]>("/api/regions");
}

export function getRegion(id: string): Promise<RegionDetail> {
  return getJSON<RegionDetail>(`/api/regions/${id}`);
}

export function getModelMetrics(): Promise<ModelMetrics> {
  return getJSON<ModelMetrics>("/api/model-metrics");
}

export function imageUrl(path: string): string {
  return `${API_BASE}${path}`;
}
