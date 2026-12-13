from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from app import create_app
from services.hybrid_detection import HybridDetectionService


ROOT = Path(__file__).resolve().parents[1]
VALID = {
    "aircraft_id": "hybrid-test",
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
    return test_app.test_client()


def test_normal_manual_observation_has_separate_detector_results(client):
    response = client.post("/api/predict/manual", json=VALID)
    assert response.status_code == 200
    data = response.get_json()["data"]
    assert data["decision"]["final_prediction"] == "NORMAL"
    assert data["isolation_forest"]["prediction"] == "Normal"
    assert data["threshold_validation"]["threshold_violation"] is False
    assert data["scores"]["decision_score"] >= 0
    assert "confidence" not in data
    assert data["model_input"]["available_feature_count"] < data["model_input"]["total_feature_count"]


def test_unusual_but_plausible_combination_is_a_statistical_anomaly(client):
    payload = {
        **VALID,
        "altitude_ft": 45000,
        "ground_speed_kts": 599,
        "latitude": 41.6,
        "longitude": -77.6,
        "range_nm": 230,
    }
    data = client.post("/api/predict/manual", json=payload).get_json()["data"]
    assert data["threshold_validation"]["critical_violation"] is False
    assert data["isolation_forest"]["prediction"] == "Anomaly"
    assert data["decision"]["final_prediction"] == "ANOMALY"
    assert data["decision"]["severity"] == "high"


def test_critical_thresholds_detect_impossible_values_and_multiple_violations(client):
    payload = {
        **VALID,
        "ground_speed_kts": -20,
        "latitude": 91,
        "longitude": 181,
        "range_nm": -3,
    }
    data = client.post("/api/predict/manual", json=payload).get_json()["data"]
    result = data["threshold_validation"]
    assert result["critical_violation"] is True
    assert {item["feature"] for item in result["violations"]} == {
        "ground_speed_kts",
        "latitude",
        "longitude",
        "range_nm",
    }
    assert all(item["actual_value"] is not None for item in result["violations"])
    assert all(item["reason"] and item["threshold"] for item in result["violations"])
    assert data["decision"]["final_prediction"] == "ANOMALY"
    assert data["decision"]["severity"] == "critical"


def test_angular_encoding_warnings_do_not_become_physical_impossibilities(client):
    payload = {**VALID, "heading_deg": -1, "bearing_deg": 181}
    data = client.post("/api/predict/manual", json=payload).get_json()["data"]
    assert data["threshold_validation"]["threshold_violation"] is True
    assert data["threshold_validation"]["critical_violation"] is False
    assert {item["severity"] for item in data["threshold_validation"]["violations"]} == {"warning"}


def test_missing_values_return_unknown_and_malformed_values_are_rejected(client):
    missing = dict(VALID)
    del missing["longitude"]
    incomplete = client.post("/api/predict/manual", json=missing)
    assert incomplete.status_code == 200
    assert incomplete.get_json()["data"]["decision"]["final_prediction"] == "UNKNOWN"
    for value in (float("nan"), float("inf"), "not-numeric", True):
        response = client.post(
            "/api/predict/manual", json={**VALID, "altitude_ft": value}
        )
        assert response.status_code == 422
    missing_value = client.post(
        "/api/predict/manual", json={**VALID, "altitude_ft": None}
    )
    assert missing_value.get_json()["data"]["decision"]["final_prediction"] == "UNKNOWN"


def test_historical_records_include_both_detection_paths(client):
    response = client.get("/api/model")
    assert response.status_code == 200
    aircraft_id = response.get_json()["data"]["dashboard_summary"]["recent_suspicious_observations"][0]["aircraft_id"]
    history = client.get(f"/api/aircraft/{aircraft_id}/history")
    assert history.status_code == 200
    first = history.get_json()["data"]["observations"][0]
    assert first["prediction"] in {"Normal", "Anomaly", "Unknown"}
    assert first["isolation_forest"]["prediction"] in {"Normal", "Anomaly"}
    assert "threshold_violation" in first["threshold_validation"]
    assert first["decision"]["final_prediction"] == first["prediction"].upper()


def test_historical_physical_violations_are_retained_for_threshold_detection(tmp_path):
    source = ROOT / "data" / "tartanaviation_adsb_19k_clean.csv"
    frame = pd.read_csv(source, nrows=1)
    frame.loc[0, "ground_speed_kts"] = -20
    frame.loc[0, "latitude"] = 91
    frame.loc[0, "longitude"] = 181
    frame.loc[0, "range_nm"] = -3
    frame.loc[0, "heading_deg"] = -1
    frame.loc[0, "bearing_deg"] = 181
    dataset = tmp_path / "physical-violations.csv"
    frame.to_csv(dataset, index=False)

    test_app = create_app({"HISTORICAL_DATASET": dataset})
    history = test_app.test_client().get(
        f"/api/aircraft/{frame.loc[0, 'aircraft_id']}/history"
    )
    assert history.status_code == 200
    observation = history.get_json()["data"]["observations"][0]
    assert observation["prediction"] == "Anomaly"
    assert observation["isolation_forest"]["prediction"] in {"Normal", "Anomaly"}
    assert observation["threshold_validation"]["critical_violation"] is True
    violations = observation["threshold_validation"]["violations"]
    assert {item["feature"] for item in violations} == {
        "ground_speed_kts",
        "latitude",
        "longitude",
        "range_nm",
        "heading_deg",
        "bearing_deg",
    }
    assert {
        item["feature"]: item["severity"] for item in violations
    }["heading_deg"] == "warning"
    assert {
        item["feature"]: item["severity"] for item in violations
    }["bearing_deg"] == "warning"


def test_shared_classifier_supports_unknown_for_insufficient_data():
    threshold_result = {
        "threshold_violation": False,
        "critical_violation": False,
        "violations": [],
        "status": "clear",
    }
    decision = HybridDetectionService.classify(None, threshold_result)
    assert decision["final_prediction"] == "UNKNOWN"
    assert decision["severity"] == "unknown"


def test_no_browser_range_attributes_block_unusual_manual_values():
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    manual_fields = re.findall(
        r'<input\b[^>]*\bname="(?:altitude_ft|ground_speed_kts|heading_deg|bearing_deg|latitude|longitude|range_nm)"[^>]*>',
        html,
    )
    assert len(manual_fields) == 7
    assert all(not re.search(r"\b(?:min|max)=", field) for field in manual_fields)
    assert all('type="number"' in field and 'step="any"' in field for field in manual_fields)
