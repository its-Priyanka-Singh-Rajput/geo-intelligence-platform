"use client";

import { MapContainer, TileLayer, CircleMarker, Tooltip } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import type { RegionSummary } from "@/lib/api";

function colorForIou(iou: number): string {
  if (iou >= 0.5) return "#43c17a";
  if (iou >= 0.25) return "#e3b341";
  return "#ff6b6b";
}

export default function RegionMap({
  regions,
  selectedId,
  onSelect,
}: {
  regions: RegionSummary[];
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  const center: [number, number] =
    regions.length > 0 ? [regions[0].lat, regions[0].lon] : [31.0, -100.0];

  return (
    <MapContainer
      center={center}
      zoom={5.4}
      scrollWheelZoom={true}
      style={{ width: "100%", height: "100%" }}
    >
      <TileLayer
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
      />
      {regions.map((r) => (
        <CircleMarker
          key={r.id}
          center={[r.lat, r.lon]}
          radius={r.id === selectedId ? 14 : 10}
          pathOptions={{
            color: r.id === selectedId ? "#33c5ff" : colorForIou(r.iou),
            fillColor: colorForIou(r.iou),
            fillOpacity: 0.75,
            weight: r.id === selectedId ? 3 : 2,
          }}
          eventHandlers={{
            click: () => onSelect(r.id),
          }}
        >
          <Tooltip direction="top" offset={[0, -6]}>
            <strong>{r.name}</strong>
            <br />
            IoU: {r.iou.toFixed(3)}
          </Tooltip>
        </CircleMarker>
      ))}
    </MapContainer>
  );
}
