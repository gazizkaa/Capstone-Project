"""
FastAPI Backend — Thin Vertical Slice for Astana Urban Heat XAI DSS.
Serves pilot 300x300 m grid cells, priority ranking presets (60/40, 80/20, 40/60),
TreeSHAP local explanations, and rule-based NBS feasibility screening.
"""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from poc.spatial_leakage_and_shap_poc import (
    CRS_PROJECTED,
    FEATURE_COLS,
    evaluate_models,
    generate_astana_pilot_grid,
)

app = FastAPI(
    title="Astana Urban Heat XAI Decision Support API",
    version="0.1.0-week4",
    description="Explainable AI DSS prototype for screening summer daytime surface heat in Astana.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize deterministic pilot state on startup
_DF = generate_astana_pilot_grid(seed=42)
_MODEL_STATE = evaluate_models(_DF)
_DF["predicted_lst_celsius"] = [round(float(x), 3) for x in _MODEL_STATE["all_preds"]]
_SHAP_MATRIX = _MODEL_STATE["shap_values"]
_BASE_VALUE = _MODEL_STATE["base_value"]

WEIGHT_PRESETS: dict[str, tuple[float, float]] = {
    "60/40": (0.60, 0.40),
    "80/20": (0.80, 0.20),
    "40/60": (0.40, 0.60),
}

DISCLAIMER_TEXT = (
    "Scientific Caveat: Values represent summer daytime satellite Land Surface Temperature (LST), "
    "not pedestrian-level air temperature. SHAP values explain model feature attributions for LST "
    "and do NOT represent guaranteed causal °C cooling from tree planting in Astana's continental climate."
)


class CellDetailResponse(BaseModel):
    grid_id: str
    crs: str
    block_id: str
    center_lat: float
    center_lon: float
    observed_lst_celsius: float
    predicted_lst_celsius: float
    base_value_celsius: float
    ndvi: float
    built_up_frac: float
    bare_ground_frac: float
    water_frac: float
    priority_preset: str
    priority_score: float
    shap_attributions: dict[str, float]
    nbs_recommendations: list[str]
    feasibility_caveats: list[str]
    disclaimer: str


def _compute_priority_scores(w_lst: float, w_ndvi: float) -> list[float]:
    scores = w_lst * _DF["lst_pct"] + w_ndvi * _DF["ndvi_deficit_pct"]
    return [round(float(s), 2) for s in scores]


def _screen_nbs(row: dict) -> tuple[list[str], list[str]]:
    recs: list[str] = []
    caveats: list[str] = [
        "Field inspection required before civil works (verify underground utilities & right-of-way).",
        "Drought-tolerant native/adapted species and municipal irrigation plan required for Astana.",
    ]
    if row["built_up_frac"] >= 0.55 and row["ndvi"] < 0.25:
        recs.append("Street-corridor shade trees & vegetated transit-stop micro-pocket")
        caveats.append("High impervious cover (>55%): limited soil volume; evaluate root-zone trenches.")
    if row["bare_ground_frac"] >= 0.20:
        recs.append("Permeable bioswale & multi-layer shrub/tree buffer on bare lot")
    if not recs:
        recs.append("Canopy maintenance & targeted understory infill along pedestrian paths")
    return recs, caveats


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "crs": CRS_PROJECTED, "cells": str(len(_DF))}


@app.get("/api/grid")
def get_grid(
    preset: Literal["60/40", "80/20", "40/60"] = Query(default="60/40"),
) -> dict:
    w_lst, w_ndvi = WEIGHT_PRESETS[preset]
    scores = _compute_priority_scores(w_lst, w_ndvi)
    df_copy = _DF.copy()
    df_copy["priority_score"] = scores
    df_copy["priority_rank"] = df_copy["priority_score"].rank(ascending=False, method="min").astype(int)

    features = []
    dlat, dlon = 0.00135, 0.00215
    for row in df_copy.to_dict(orient="records"):
        lat, lon = row["center_lat"], row["center_lon"]
        features.append(
            {
                "type": "Feature",
                "id": row["grid_id"],
                "properties": row,
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [lon - dlon, lat - dlat],
                            [lon + dlon, lat - dlat],
                            [lon + dlon, lat + dlat],
                            [lon - dlon, lat + dlat],
                            [lon - dlon, lat - dlat],
                        ]
                    ],
                },
            }
        )
    return {
        "type": "FeatureCollection",
        "preset": preset,
        "weights": {"lst_pct": w_lst, "ndvi_deficit_pct": w_ndvi},
        "disclaimer": DISCLAIMER_TEXT,
        "features": features,
    }


@app.get("/api/top-sites")
def get_top_sites(
    preset: Literal["60/40", "80/20", "40/60"] = Query(default="60/40"),
    limit: int = Query(default=10, ge=1, le=50),
) -> dict:
    w_lst, w_ndvi = WEIGHT_PRESETS[preset]
    df_copy = _DF.copy()
    df_copy["priority_score"] = _compute_priority_scores(w_lst, w_ndvi)
    top_df = df_copy.sort_values(by=["priority_score", "grid_id"], ascending=[False, True]).head(limit)
    return {
        "preset": preset,
        "top_grid_ids": top_df["grid_id"].tolist(),
        "sites": top_df[
            ["grid_id", "lst_celsius", "predicted_lst_celsius", "ndvi", "built_up_frac", "priority_score"]
        ].to_dict(orient="records"),
    }


@app.get("/api/cells/{grid_id}", response_model=CellDetailResponse)
def get_cell_detail(
    grid_id: str,
    preset: Literal["60/40", "80/20", "40/60"] = Query(default="60/40"),
) -> CellDetailResponse:
    matches = _DF.index[_DF["grid_id"] == grid_id].tolist()
    if not matches:
        raise HTTPException(status_code=404, detail=f"Grid cell '{grid_id}' not found.")

    idx = matches[0]
    row = _DF.loc[idx].to_dict()
    w_lst, w_ndvi = WEIGHT_PRESETS[preset]
    priority_score = round(w_lst * float(row["lst_pct"]) + w_ndvi * float(row["ndvi_deficit_pct"]), 2)
    shap_dict = {col: round(float(val), 4) for col, val in zip(FEATURE_COLS, _SHAP_MATRIX[idx])}
    recs, caveats = _screen_nbs(row)

    return CellDetailResponse(
        grid_id=row["grid_id"],
        crs=row["crs"],
        block_id=row["block_id"],
        center_lat=row["center_lat"],
        center_lon=row["center_lon"],
        observed_lst_celsius=row["lst_celsius"],
        predicted_lst_celsius=row["predicted_lst_celsius"],
        base_value_celsius=round(_BASE_VALUE, 4),
        ndvi=row["ndvi"],
        built_up_frac=row["built_up_frac"],
        bare_ground_frac=row["bare_ground_frac"],
        water_frac=row["water_frac"],
        priority_preset=preset,
        priority_score=priority_score,
        shap_attributions=shap_dict,
        nbs_recommendations=recs,
        feasibility_caveats=caveats,
        disclaimer=DISCLAIMER_TEXT,
    )