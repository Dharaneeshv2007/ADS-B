"""Integration tests for the saved-model Flask API."""

from __future__ import annotations

import csv
import unittest
from pathlib import Path

from app import app


ROOT = Path(__file__).resolve().parents[1]
VALID_PAYLOAD = {
    "aircraft_id": "manual-test-1",
    "altitude_ft": 12000,
    "ground_speed_kts": 220,
    "heading_deg": 359,
    "latitude": 40.5,
    "longitude": -80.0,
    "range_nm": 12,
    "bearing_deg": 179,
}


class PredictionAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = app.test_client()
        with (ROOT / "data" / "tartanaviation_adsb_19k_clean.csv").open(
            newline="", encoding="utf-8-sig"
        ) as stream:
            cls.aircraft_id = next(csv.DictReader(stream))["aircraft_id"]

    def test_health_and_model_contract(self) -> None:
        health = self.client.get("/health")
        model = self.client.get("/api/model")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.get_json()["data"]["model_loaded"])
        model_data = model.get_json()["data"]
        self.assertEqual(model_data["algorithm"], "IsolationForest")
        self.assertNotIn("aircraft_id", model_data["feature_order"])
        summary = model_data["dashboard_summary"]
        self.assertEqual(
            summary["normal_observations"] + summary["anomalous_observations"],
            summary["total_observations"],
        )
        self.assertEqual(summary["unknown_observations"], 0)
        self.assertEqual(summary["unique_aircraft"], 4946)
        self.assertFalse(summary["ground_truth_labels_available"])
        self.assertTrue(all("aircraft_id" in item for item in summary["recent_suspicious_observations"]))

    def test_dashboard_is_served_by_the_flask_application(self) -> None:
        for path in ("/", "/style.css", "/script.js"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                response.close()

    def test_manual_prediction_uses_saved_score_direction(self) -> None:
        response = self.client.post("/api/predict/manual", json=VALID_PAYLOAD)
        self.assertEqual(response.status_code, 200)
        data = response.get_json()["data"]
        self.assertEqual(data["aircraft_id"], VALID_PAYLOAD["aircraft_id"])
        self.assertIn(data["prediction"]["label"], {"Normal", "Anomaly"})
        self.assertIn("top_features", data["explanation"])
        decision_score = data["scores"]["decision_score"]
        if data["prediction"]["is_anomaly"]:
            self.assertLess(decision_score, 0)
        else:
            self.assertGreaterEqual(decision_score, 0)

    def test_manual_validation_rejects_missing_nonfinite_and_reports_invalid_geo(self) -> None:
        missing = dict(VALID_PAYLOAD)
        missing.pop("longitude")
        nonfinite = {**VALID_PAYLOAD, "altitude_ft": float("inf")}
        invalid_geo = {**VALID_PAYLOAD, "latitude": 91}
        incomplete = self.client.post("/api/predict/manual", json=missing)
        self.assertEqual(incomplete.status_code, 200)
        self.assertEqual(
            incomplete.get_json()["data"]["decision"]["final_prediction"], "UNKNOWN"
        )
        self.assertEqual(self.client.post("/api/predict/manual", json=nonfinite).status_code, 422)
        response = self.client.post("/api/predict/manual", json=invalid_geo)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["data"]["threshold_validation"]["critical_violation"])

    def test_historical_outputs_are_observation_level(self) -> None:
        history_response = self.client.get(
            f"/api/aircraft/{self.aircraft_id}/history"
        )
        analysis_response = self.client.get(
            f"/api/aircraft/{self.aircraft_id}/analysis"
        )
        self.assertEqual(history_response.status_code, 200)
        self.assertEqual(analysis_response.status_code, 200)
        history = history_response.get_json()["data"]
        analysis = analysis_response.get_json()["data"]
        observations = history["observations"]
        self.assertEqual(len(observations), history["observation_count"])
        self.assertEqual(
            len(analysis["normal_observations"])
            + len(analysis["anomalous_observations"]),
            len(analysis["observations"]),
        )
        self.assertIsNone(analysis["historical_assessment"]["aircraft_level_classification"])
        expected_timestamps = [
            item["timestamp"] for item in analysis["anomalous_observations"]
        ]
        self.assertEqual(analysis["anomalous_timestamps"], expected_timestamps)

    def test_phase4_analysis_endpoints_are_observation_level(self) -> None:
        analysis = self.client.get(f"/api/aircraft/{self.aircraft_id}/analysis")
        patterns = self.client.get("/api/patterns")
        report = self.client.get(f"/api/aircraft/{self.aircraft_id}/report")
        export = self.client.get(f"/api/aircraft/{self.aircraft_id}/export.csv")
        self.assertEqual(analysis.status_code, 200)
        analysis_data = analysis.get_json()["data"]
        self.assertIn("behavior_fingerprint", analysis_data)
        self.assertIn("monitoring_priority", analysis_data)
        self.assertIn("anomaly_event_timeline", analysis_data)
        self.assertEqual(patterns.status_code, 200)
        self.assertIn("geographic_clusters", patterns.get_json()["data"])
        self.assertEqual(report.status_code, 200)
        self.assertEqual(report.get_json()["data"]["report_type"], "aircraft_behavior_analysis")
        self.assertEqual(export.status_code, 200)
        self.assertEqual(export.mimetype, "text/csv")
        self.assertIn("model_label", export.get_data(as_text=True).splitlines()[0])

    def test_unknown_aircraft_has_structured_404(self) -> None:
        response = self.client.get("/api/aircraft/not-in-dataset/history")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.get_json()["error"]["code"], "aircraft_not_found")


if __name__ == "__main__":
    unittest.main()