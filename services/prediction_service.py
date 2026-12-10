"""Manual, single-observation prediction using persisted Phase 1 artifacts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from services.explanation_service import ExplanationService
from services.model_loader import ModelLoadingService


class PredictionService:
    def __init__(
        self,
        model_service: ModelLoadingService,
        explanation_service: ExplanationService,
    ):
        self.model_service = model_service
        self.explanation_service = explanation_service

    def _manual_features(self, payload: dict[str, object]) -> pd.DataFrame:
        values = {name: np.nan for name in self.model_service.feature_names}
        values.update(
            {
                "altitude_ft": payload["altitude_ft"],
                "ground_speed_kts": payload["ground_speed_kts"],
                "heading_sin": np.sin(np.deg2rad(float(payload["heading_deg"]) % 360.0)),
                "heading_cos": np.cos(np.deg2rad(float(payload["heading_deg"]) % 360.0)),
                "latitude": payload["latitude"],
                "longitude": payload["longitude"],
                "range_nm": payload["range_nm"],
                "bearing_sin": np.sin(np.deg2rad(float(payload["bearing_deg"]))),
                "bearing_cos": np.cos(np.deg2rad(float(payload["bearing_deg"]))),
            }
        )
        return pd.DataFrame([values], columns=self.model_service.feature_names)

    def predict_manual(self, payload: dict[str, object]) -> dict[str, object]:
        features = self._manual_features(payload)
        scores = self.model_service.score_features(features)
        prediction = int(scores["predictions"][0])
        decision_score = float(scores["decision_scores"][0])
        anomaly_score = float(scores["anomaly_scores"][0])
        quality_flags = []
        if float(payload["altitude_ft"]) < 0:
            quality_flags.append("negative_altitude_requires_source_confirmation")
        if float(payload["ground_speed_kts"]) == 0:
            quality_flags.append("zero_ground_speed_may_be_valid_or_missing")
        if float(payload["heading_deg"]) % 360.0 == 0:
            quality_flags.append("heading_encodes_north_or_zero_value")
        if float(payload["heading_deg"]) == 360.0:
            quality_flags.append("heading_360_normalized_to_0_degrees")

        return {
            "aircraft_id": payload["aircraft_id"],
            "prediction": {
                "label": "Anomaly" if prediction == -1 else "Normal",
                "is_anomaly": prediction == -1,
                "scope": "This single observation only; it is not an aircraft-level classification.",
            },
            "scores": {
                "decision_score": decision_score,
                "decision_score_direction": "Higher is more normal; values below zero are flagged as anomalies by this Isolation Forest.",
                "anomaly_score": anomaly_score,
                "anomaly_score_direction": "Higher is more anomalous; this is the negative of decision_score.",
            },
            "explanation": self.explanation_service.explain(features),
            "context": {
                "statistical_anomaly": prediction == -1,
                "data_quality_flags": quality_flags,
                "potentially_unusual_flight_behavior": "not_assessed; a statistical flag is not an operational conclusion",
            },
        }