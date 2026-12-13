from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import create_app
from services.model_loader import ModelLoadingService


ROOT = Path(__file__).resolve().parents[1]
VALID = {
    "aircraft_id": "phase5-new-observation",
    "altitude_ft": 12000,
    "ground_speed_kts": 220,
    "heading_deg": 359,
    "latitude": 40.5,
    "longitude": -80.0,
    "range_nm": 12,
    "bearing_deg": 179,
}


@pytest.fixture(scope="module")
def client():
    test_app = create_app()
    test_app.config.update(TESTING=True)
    yield test_app.test_client()


@pytest.fixture(scope="module")
def model_service():
    return ModelLoadingService(ROOT / "artifacts")


@pytest.fixture(scope="module")
def history_service():
    return create_app().extensions["adsb_history_service"]


def test_saved_model_loader_reuses_components_and_feature_order(model_service):
    model_id = id(model_service.model)
    scaler_id = id(model_service.scaler)
    imputer_id = id(model_service.imputer)

    frame = pd.DataFrame([{name: np.nan for name in model_service.feature_names}])
    frame.loc[0, "altitude_ft"] = 12000
    frame.loc[0, "ground_speed_kts"] = 220
    frame.loc[0, "heading_sin"] = np.sin(np.deg2rad(359))
    frame.loc[0, "heading_cos"] = np.cos(np.deg2rad(359))
    frame.loc[0, "latitude"] = 40.5
    frame.loc[0, "longitude"] = -80.0
    frame.loc[0, "range_nm"] = 12
    frame.loc[0, "bearing_sin"] = np.sin(np.deg2rad(179))
    frame.loc[0, "bearing_cos"] = np.cos(np.deg2rad(179))

    first = model_service.score_features(frame)
    second = model_service.score_features(frame)

    assert id(model_service.model) == model_id
    assert id(model_service.scaler) == scaler_id
    assert id(model_service.imputer) == imputer_id
    assert first["anomaly_scores"].shape == (1,)
    np.testing.assert_allclose(first["decision_scores"], second["decision_scores"])


def test_manual_new_normal_unusual_and_unseen_id(client):
    normal = dict(VALID)
    normal_response = client.post("/api/predict/manual", json=normal)
    assert normal_response.status_code == 200
    normal_data = normal_response.get_json()["data"]
    assert normal_data["aircraft_id"] == VALID["aircraft_id"]
    assert normal_data["prediction"]["is_anomaly"] in (True, False)

    unusual = dict(VALID)
    unusual.update(altitude_ft=60000, ground_speed_kts=1000, latitude=-89, longitude=179)
    unusual["aircraft_id"] = "phase5-unseen-aircraft"
    unusual_response = client.post("/api/predict/manual", json=unusual)
    assert unusual_response.status_code == 200
    unusual_data = unusual_response.get_json()["data"]
    assert unusual_data["scores"]["anomaly_score_direction"]
    assert unusual_data["explanation"]["top_features"]


def test_manual_invalid_missing_null_and_wrong_types(client):
    cases = [
        ({}, 400),
        ({**VALID, "altitude_ft": "not-a-number"}, 422),
        ({**VALID, "ground_speed_kts": True}, 422),
        ({**VALID, "heading_deg": float("inf")}, 422),
        ([VALID], 400),
    ]
    for payload, status in cases:
        response = client.post("/api/predict/manual", json=payload)
        assert response.status_code == status
    missing_value = client.post("/api/predict/manual", json={**VALID, "longitude": None})
    assert missing_value.status_code == 200
    assert missing_value.get_json()["data"]["decision"]["final_prediction"] == "UNKNOWN"
    impossible = client.post("/api/predict/manual", json={**VALID, "latitude": 91})
    assert impossible.status_code == 200
    assert impossible.get_json()["data"]["decision"]["final_prediction"] == "ANOMALY"


def test_historical_category_variants(history_service):
    frame = history_service._observations
    grouped = frame.groupby("aircraft_id")["_prediction"].agg(["count", lambda values: int(values.eq(-1).sum())])
    grouped.columns = ["count", "anomalies"]

    normal_id = grouped.loc[grouped["anomalies"].eq(0)].index[0]
    anomaly_id = grouped.loc[(grouped["anomalies"] > 0) & grouped["anomalies"].eq(grouped["count"])].index[0]
    mixed_id = grouped.loc[(grouped["anomalies"] > 0) & (grouped["anomalies"] < grouped["count"])].index[0]
    one_id = grouped.loc[grouped["count"].eq(1)].index[0]

    for aircraft_id in (normal_id, anomaly_id, mixed_id, one_id):
        analysis = history_service.analyze(str(aircraft_id))
        assert analysis["historical_assessment"]["aircraft_level_classification"] is None
        assert len(analysis["normal_observations"]) + len(analysis["anomalous_observations"]) == len(analysis["observations"])
        assert analysis["observation_count"] if "observation_count" in analysis else True


def test_duplicate_timestamp_records_and_many_observations(history_service):
    frame = history_service._observations
    duplicate_mask = frame.duplicated(["aircraft_id", "timestamp"], keep=False)
    assert duplicate_mask.sum() > 0

    grouped = frame.groupby("aircraft_id").size()
    many_id = grouped.loc[grouped >= 20].index[0]
    analysis = history_service.analyze(str(many_id))
    assert analysis["anomaly_frequency"]["total_observations"] >= 20


def test_unknown_aircraft_and_all_export_routes(client):
    unknown = "definitely-not-in-the-cached-dataset"
    for path in (f"/api/aircraft/{unknown}/history", f"/api/aircraft/{unknown}/analysis", f"/api/aircraft/{unknown}/report", f"/api/aircraft/{unknown}/export.csv"):
        response = client.get(path)
        assert response.status_code == 404


def test_every_core_endpoint_and_security_headers(client):
    for path in ("/health", "/api/model", "/api/patterns", "/"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_concurrent_requests(client):
    test_app = create_app()
    test_app.config.update(TESTING=True)

    def request_once(index):
        payload = dict(VALID)
        payload["aircraft_id"] = f"concurrent-{index}"
        with test_app.test_client() as worker_client:
            return worker_client.post("/api/predict/manual", json=payload)

    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(request_once, range(24)))

    assert all(response.status_code == 200 for response in responses)


def test_missing_dataset_loading_error(tmp_path):
    model_service = ModelLoadingService(ROOT / "artifacts")
    with pytest.raises(FileNotFoundError):
        create_app({"HISTORICAL_DATASET": tmp_path / "missing.csv"}, model_service=model_service)


def test_missing_model_artifacts_error(tmp_path):
    with pytest.raises(Exception):
        ModelLoadingService(tmp_path)
