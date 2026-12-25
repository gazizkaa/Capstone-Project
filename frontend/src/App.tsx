import React, { useEffect, useState } from "react";
import { MapContainer, TileLayer, GeoJSON } from "react-leaflet";

type WeightPreset = "60/40" | "80/20" | "40/60";
type MapLayerMode = "priority_score" | "lst_celsius" | "ndvi";

interface CellDetail {
  grid_id: string;
  observed_lst_celsius: number;
  predicted_lst_celsius: number;
  base_value_celsius: number;
  ndvi: number;
  built_up_frac: number;
  bare_ground_frac: number;
  priority_preset: string;
  priority_score: number;
  shap_attributions: Record<string, number>;
  nbs_recommendations: string[];
  feasibility_caveats: string[];
  disclaimer: string;
}

const API_BASE = "http://127.0.0.1:8000";

export default function App() {
  const [preset, setPreset] = useState<WeightPreset>("60/40");
  const [layer, setLayer] = useState<MapLayerMode>("priority_score");
  const [gridData, setGridData] = useState<any>(null);
  const [selectedCell, setSelectedCell] = useState<CellDetail | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/api/grid?preset=${encodeURIComponent(preset)}`)
      .then((res) => res.json())
      .then((data) => setGridData(data))
      .catch((err) => console.error("Failed to load pilot grid:", err));
  }, [preset]);

  const loadCell = (gridId: string) => {
    fetch(`${API_BASE}/api/cells/${gridId}?preset=${encodeURIComponent(preset)}`)
      .then((res) => res.json())
      .then((detail) => setSelectedCell(detail))
      .catch((err) => console.error("Failed to load cell detail:", err));
  };

  const getCellColor = (props: any) => {
    if (layer === "ndvi") {
      return props.ndvi > 0.35 ? "#2e7d32" : props.ndvi > 0.2 ? "#fbc02d" : "#d84315";
    }
    if (layer === "lst_celsius") {
      return props.lst_celsius > 38 ? "#b71c1c" : props.lst_celsius > 35 ? "#f57c00" : "#4fc3f7";
    }
    return props.priority_score > 75 ? "#8e0000" : props.priority_score > 50 ? "#ef6c00" : "#81c784";
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr", height: "100vh" }}>
      <div style={{ position: "relative" }}>
        <div
          style={{
            position: "absolute",
            top: 12,
            left: 54,
            zIndex: 1000,
            background: "#fff",
            padding: "10px 14px",
            borderRadius: 8,
            boxShadow: "0 2px 8px rgba(0,0,0,0.15)",
            display: "flex",
            gap: 12,
            alignItems: "center",
          }}
        >
          <strong>Layer:</strong>
          <select value={layer} onChange={(e) => setLayer(e.target.value as MapLayerMode)}>
            <option value="priority_score">Priority Index</option>
            <option value="lst_celsius">Daytime LST (°C)</option>
            <option value="ndvi">Vegetation (NDVI)</option>
          </select>

          <strong>Weights (LST / NDVI Deficit):</strong>
          {(["60/40", "80/20", "40/60"] as WeightPreset[]).map((w) => (
            <button
              key={w}
              onClick={() => setPreset(w)}
              style={{
                fontWeight: preset === w ? "bold" : "normal",
                background: preset === w ? "#1565c0" : "#eee",
                color: preset === w ? "#fff" : "#111",
                border: "none",
                borderRadius: 4,
                padding: "4px 8px",
                cursor: "pointer",
              }}
            >
              {w}
            </button>
          ))}
        </div>

        <MapContainer center={[51.131, 71.436]} zoom={13} style={{ height: "100%", width: "100%" }}>
          <TileLayer
            attribution="&copy; OpenStreetMap contributors"
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />
          {gridData && (
            <GeoJSON
              key={`${preset}-${layer}`}
              data={gridData}
              style={(feature) => ({
                fillColor: getCellColor(feature?.properties || {}),
                weight: 1,
                color: "#333",
                fillOpacity: 0.55,
              })}
              onEachFeature={(feature, mapLayer) => {
                mapLayer.on("click", () => loadCell(feature.properties.grid_id));
              }}
            />
          )}
        </MapContainer>
      </div>

      <aside style={{ padding: 20, overflowY: "auto", borderLeft: "1px solid #ddd" }}>
        <h2 style={{ marginTop: 0 }}>Astana Urban Heat XAI DSS</h2>
        <p style={{ fontSize: 12, background: "#fff8e1", padding: 10, borderRadius: 6 }}>
          {gridData?.disclaimer ||
            "Summer daytime satellite LST (not air temperature). SHAP explains model predictions, not causal cooling."}
        </p>

        {!selectedCell ? (
          <p>Click any 300 × 300 m grid cell on the map to inspect LST drivers and NBS screening caveats.</p>
        ) : (
          <div>
            <h3>Cell {selectedCell.grid_id}</h3>
            <ul>
              <li>Observed Daytime LST: <strong>{selectedCell.observed_lst_celsius} °C</strong></li>
              <li>Predicted LST: <strong>{selectedCell.predicted_lst_celsius} °C</strong> (Base: {selectedCell.base_value_celsius} °C)</li>
              <li>NDVI: <strong>{selectedCell.ndvi}</strong> | Built-Up: <strong>{(selectedCell.built_up_frac * 100).toFixed(0)}%</strong></li>
              <li>Priority Score ({selectedCell.priority_preset}): <strong>{selectedCell.priority_score}</strong></li>
            </ul>

            <h4>Local SHAP Feature Attributions (°C)</h4>
            <ul>
              {Object.entries(selectedCell.shap_attributions).map(([feat, val]) => (
                <li key={feat}>
                  {feat}: <strong>{val >= 0 ? `+${val}` : val} °C</strong>
                </li>
              ))}
            </ul>

            <h4>Screened NBS Options</h4>
            <ul>
              {selectedCell.nbs_recommendations.map((r, i) => (
                <li key={i}>{r}</li>
              ))}
            </ul>

            <h4>Feasibility Caveats</h4>
            <ul>
              {selectedCell.feasibility_caveats.map((c, i) => (
                <li key={i}>{c}</li>
              ))}
            </ul>
          </div>
        )}
      </aside>
    </div>
  );
}