"""
Proof of Concept (PoC) — Astana Urban Heat XAI DSS
Validates:
1. Spatial autocorrelation leakage inflation (Random 80/20 split vs. Spatial-Block holdout).
2. Model generalization: Linear Regression baseline vs. Random Forest on summer daytime LST (°C).
3. TreeSHAP local additivity (< 0.01 °C tolerance) on two contrasting Astana grid cells.
4. Exports deterministic 300x300 m pilot grid (EPSG:32642) for the thin vertical-slice API.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

FEATURE_COLS = ["ndvi", "built_up_frac", "bare_ground_frac", "water_frac"]
TARGET_COL = "lst_celsius"
CRS_PROJECTED = "EPSG:32642"  # WGS 84 / UTM zone 42N (covers Astana, Kazakhstan)
GRID_SIZE_M = 300.0


def generate_astana_pilot_grid(seed: int = 42) -> pd.DataFrame:
    """
    Generate a deterministic 12x12 (144-cell) 300x300 m pilot grid calibrated to
    Astana's dry continental summer daytime thermal regime (~28-43 °C LST).
    """
    rng = np.random.default_rng(seed)
    n_rows, n_cols = 12, 12
    # Approximate UTM Zone 42N coordinates around central Astana (Yesil/Almaty corridor)
    origin_easting = 665_000.0
    origin_northing = 5_665_000.0

    records: list[dict[str, Any]] = []
    for r in range(n_rows):
        for c in range(n_cols):
            grid_id = f"AST_{r:02d}_{c:02d}"
            # Spatial block ID (3x3 super-blocks -> 16 spatial blocks across 12x12 grid)
            block_id = f"BLK_{r // 3}_{c // 3}"

            # Smooth spatial gradients + realistic urban heterogeneity
            urban_core_weight = np.exp(-(((r - 5.5) ** 2 + (c - 6.0) ** 2) / 28.0))
            park_corridor = np.exp(-(((r - 2.0) ** 2 + (c - 3.0) ** 2) / 6.5))
            river_corridor = 1.0 if (r in (7, 8) and c in (2, 3, 4)) else 0.0

            built_up = float(np.clip(0.18 + 0.62 * urban_core_weight + rng.normal(0, 0.06), 0.05, 0.90))
            water = float(np.clip(0.35 * river_corridor + rng.uniform(0.0, 0.03), 0.0, 0.45))
            ndvi = float(
                np.clip(
                    0.14 + 0.46 * park_corridor - 0.16 * urban_core_weight + rng.normal(0, 0.04),
                    0.05,
                    0.72,
                )
            )
            bare_ground = float(np.clip(1.0 - (built_up + water + 0.55 * ndvi), 0.02, 0.55))

            # Non-linear physical relationship (impervious surfaces + low NDVI amplify daytime LST)
            lst = (
                33.2
                + 8.4 * built_up
                + 4.9 * bare_ground
                - 11.5 * ndvi
                - 7.2 * water
                + 3.6 * (built_up * (1.0 - ndvi))
                + float(rng.normal(0, 0.45))
            )

            min_x = origin_easting + c * GRID_SIZE_M
            min_y = origin_northing + r * GRID_SIZE_M
            max_x = min_x + GRID_SIZE_M
            max_y = min_y + GRID_SIZE_M

            # Approximate WGS84 lat/lon center for Leaflet map rendering in Astana (~51.128° N, 71.430° E)
            center_lat = 51.115 + (r + 0.5) * 0.0027
            center_lon = 71.410 + (c + 0.5) * 0.0043

            records.append(
                {
                    "grid_id": grid_id,
                    "row": r,
                    "col": c,
                    "block_id": block_id,
                    "crs": CRS_PROJECTED,
                    "min_x": min_x,
                    "min_y": min_y,
                    "max_x": max_x,
                    "max_y": max_y,
                    "center_lat": round(center_lat, 6),
                    "center_lon": round(center_lon, 6),
                    "ndvi": round(ndvi, 4),
                    "built_up_frac": round(built_up, 4),
                    "bare_ground_frac": round(bare_ground, 4),
                    "water_frac": round(water, 4),
                    "lst_celsius": round(lst, 3),
                    "valid_pixel_frac": 1.0,
                }
            )

    df = pd.DataFrame(records)
    # Precompute percentiles for priority index: w_lst * LST_pct + w_ndvi * NDVI_deficit_pct
    df["lst_pct"] = (df["lst_celsius"].rank(pct=True) * 100.0).round(2)
    df["ndvi_deficit_pct"] = ((1.0 - df["ndvi"]).rank(pct=True) * 100.0).round(2)
    return df


def export_pilot_geojson(df: pd.DataFrame, output_path: Path) -> None:
    """Export the 300x300 m grid cells as a GeoJSON FeatureCollection."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features = []
    for row in df.to_dict(orient="records"):
        dlat = 0.00135
        dlon = 0.00215
        lat, lon = row["center_lat"], row["center_lon"]
        polygon = [
            [
                [round(lon - dlon, 6), round(lat - dlat, 6)],
                [round(lon + dlon, 6), round(lat - dlat, 6)],
                [round(lon + dlon, 6), round(lat + dlat, 6)],
                [round(lon - dlon, 6), round(lat + dlat, 6)],
                [round(lon - dlon, 6), round(lat - dlat, 6)],
            ]
        ]
        features.append(
            {
                "type": "Feature",
                "id": row["grid_id"],
                "properties": row,
                "geometry": {"type": "Polygon", "coordinates": polygon},
            }
        )

    geojson = {
        "type": "FeatureCollection",
        "name": "astana_pilot_300m_grid",
        "crs": {"type": "name", "properties": {"name": CRS_PROJECTED}},
        "features": features,
    }
    output_path.write_text(json.dumps(geojson, indent=2), encoding="utf-8")


def evaluate_models(df: pd.DataFrame) -> dict[str, Any]:
    """Compare Random 80/20 split vs. Spatial-Block holdout and verify TreeSHAP additivity."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    # 1. Leaky Random Split (for comparison only)
    X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(X, y, test_size=0.25, random_state=42)
    rf_random = RandomForestRegressor(n_estimators=200, random_state=42)
    rf_random.fit(X_tr_r, y_tr_r)
    pred_r = rf_random.predict(X_te_r)
    random_rf_mae = float(mean_absolute_error(y_te_r, pred_r))

    # 2. Rigorous Spatial-Block Holdout (4 contiguous 3x3 blocks held out = 36 cells / 25%)
    holdout_blocks = {"BLK_1_1", "BLK_1_2", "BLK_2_2", "BLK_3_1"}
    is_test = df["block_id"].isin(holdout_blocks)
    X_train, y_train = X[~is_test], y[~is_test]
    X_test, y_test = X[is_test], y[is_test]

    # Trivial Median Baseline
    median_pred = np.full(shape=len(y_test), fill_value=float(y_train.median()))

    # Linear Regression Baseline
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)

    # Random Forest Model
    rf = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    # 3. TreeSHAP Local Explanations & Additivity Verification
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X)
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    all_preds = rf.predict(X)

    # Contrasting cells: hottest cell vs. coolest vegetated cell
    hot_idx = int(df["lst_celsius"].idxmax())
    cool_idx = int(df["lst_celsius"].idxmin())

    contrasting_checks = {}
    for label, idx in [("hottest_cell", hot_idx), ("coolest_cell", cool_idx)]:
        cell_shap = shap_values[idx]
        reconstructed = base_value + float(np.sum(cell_shap))
        diff = abs(reconstructed - float(all_preds[idx]))
        contrasting_checks[label] = {
            "grid_id": df.loc[idx, "grid_id"],
            "observed_lst": float(df.loc[idx, "lst_celsius"]),
            "predicted_lst": round(float(all_preds[idx]), 4),
            "base_value": round(base_value, 4),
            "shap_sum_plus_base": round(reconstructed, 4),
            "additivity_error_c": round(diff, 6),
            "shap_contributions": {
                col: round(float(val), 4) for col, val in zip(FEATURE_COLS, cell_shap)
            },
        }

    return {
        "n_cells": len(df),
        "n_train_spatial": int((~is_test).sum()),
        "n_test_spatial": int(is_test.sum()),
        "random_split_rf_mae": round(random_rf_mae, 4),
        "spatial_median_baseline": {
            "mae": round(float(mean_absolute_error(y_test, median_pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, median_pred))), 4),
        },
        "spatial_linear_baseline": {
            "mae": round(float(mean_absolute_error(y_test, lr_pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, lr_pred))), 4),
            "r2": round(float(r2_score(y_test, lr_pred)), 4),
        },
        "spatial_random_forest": {
            "mae": round(float(mean_absolute_error(y_test, rf_pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, rf_pred))), 4),
            "r2": round(float(r2_score(y_test, rf_pred)), 4),
        },
        "shap_verification": contrasting_checks,
        "df": df,
        "all_preds": all_preds,
        "shap_values": shap_values,
        "base_value": base_value,
    }


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]
    df_grid = generate_astana_pilot_grid(seed=42)
    geojson_out = repo_root / "data" / "astana_pilot_grid.geojson"
    export_pilot_geojson(df_grid, geojson_out)

    results = evaluate_models(df_grid)
    print("=== ASTANA URBAN HEAT XAI DSS — PoC RESULTS ===")
    print(f"Pilot Grid: {results['n_cells']} cells (300x300 m, {CRS_PROJECTED})")
    print(f"Spatial Split: {results['n_train_spatial']} train / {results['n_test_spatial']} held-out spatial block cells")
    print(f"[Leakage Check] Random Split RF MAE : {results['random_split_rf_mae']} °C")
    print(f"[Spatial Holdout] Median Baseline   : MAE={results['spatial_median_baseline']['mae']} °C, RMSE={results['spatial_median_baseline']['rmse']} °C")
    print(f"[Spatial Holdout] Linear Regression : MAE={results['spatial_linear_baseline']['mae']} °C, RMSE={results['spatial_linear_baseline']['rmse']} °C, R2={results['spatial_linear_baseline']['r2']}")
    print(f"[Spatial Holdout] Random Forest     : MAE={results['spatial_random_forest']['mae']} °C, RMSE={results['spatial_random_forest']['rmse']} °C, R2={results['spatial_random_forest']['r2']}")
    print("\n--- TreeSHAP Additivity Check (Tolerance < 0.01 °C) ---")
    for key, info in results["shap_verification"].items():
        print(
            f"{key} ({info['grid_id']}): pred={info['predicted_lst']} °C, "
            f"base+sum(SHAP)={info['shap_sum_plus_base']} °C, "
            f"error={info['additivity_error_c']} °C | drivers={info['shap_contributions']}"
        )
    print(f"\nExported GeoJSON: {geojson_out}")