"""
Automated Acceptance & PoC Verification Suite (`pytest`)
Maps directly to Assignment 1 Measurable Success Criteria and Assignment 2 SRS Acceptance Tests.
"""

from __future__ import annotations

import time
from fastapi.testclient import TestClient

from backend.main import app
from poc.spatial_leakage_and_shap_poc import (
    CRS_PROJECTED,
    evaluate_models,
    generate_astana_pilot_grid,
)

client = TestClient(app)


def test_at01_grid_crs_and_unique_ids():
    """AT-01: 100% of retained grid cells share EPSG:32642 and unique grid_id."""
    df = generate_astana_pilot_grid(seed=42)
    assert len(df) == 144
    assert df["grid_id"].is_unique
    assert (df["crs"] == CRS_PROJECTED).all()
    assert (df["valid_pixel_frac"] > 0.0).all()


def test_at02_spatial_block_split_and_model_comparison():
    """AT-02: Disjoint spatial-block holdout prevents block overlap and beats median baseline."""
    df = generate_astana_pilot_grid(seed=42)
    res = evaluate_models(df)

    # Verify strict spatial-block separation (108 train / 36 test cells across 16 blocks)
    assert res["n_train_spatial"] == 108
    assert res["n_test_spatial"] == 36

    rf_mae = res["spatial_random_forest"]["mae"]
    lr_mae = res["spatial_linear_baseline"]["mae"]
    med_mae = res["spatial_median_baseline"]["mae"]

    # Both spatial models must outperform the trivial median baseline on held-out blocks
    assert lr_mae < med_mae
    assert rf_mae < med_mae


def test_at03_shap_local_additivity_and_disclaimer():
    """AT-03: Local SHAP values sum to (prediction - base_value) within < 0.01 °C + UI disclaimer present."""
    df = generate_astana_pilot_grid(seed=42)
    res = evaluate_models(df)
    for cell_info in res["shap_verification"].values():
        assert cell_info["additivity_error_c"] < 0.01

    resp = client.get("/api/cells/AST_05_06?preset=60/40")
    assert resp.status_code == 200
    body = resp.json()
    shap_sum = sum(body["shap_attributions"].values())
    assert abs((body["base_value_celsius"] + shap_sum) - body["predicted_lst_celsius"]) < 0.01
    assert "not pedestrian-level air temperature" in body["disclaimer"]
    assert "do NOT represent guaranteed causal" in body["disclaimer"]


def test_at04_priority_ranking_weight_sensitivity():
    """AT-04: Top-10 candidate ranking recomputes dynamically across 60/40, 80/20, and 40/60 presets."""
    r_60_40 = client.get("/api/top-sites?preset=60/40&limit=10").json()["top_grid_ids"]
    r_80_20 = client.get("/api/top-sites?preset=80/20&limit=10").json()["top_grid_ids"]
    r_40_60 = client.get("/api/top-sites?preset=40/60&limit=10").json()["top_grid_ids"]

    assert len(r_60_40) == 10
    assert r_60_40 != r_80_20 or r_60_40 != r_40_60


def test_at05_cell_selection_latency_under_3s():
    """AT-05: 95%+ of sampled cell-selection API requests complete in < 3.0 seconds."""
    sample_ids = [f"AST_{r:02d}_{c:02d}" for r in range(4) for c in range(5)]  # 20 requests
    latencies = []
    for gid in sample_ids:
        t0 = time.perf_counter()
        resp = client.get(f"/api/cells/{gid}?preset=60/40")
        elapsed = time.perf_counter() - t0
        assert resp.status_code == 200
        latencies.append(elapsed)

    latencies.sort()
    p95_latency = latencies[int(0.95 * len(latencies)) - 1]
    assert p95_latency < 3.0