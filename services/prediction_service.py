"""Manual, single-observation prediction using persisted Phase 1 artifacts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from services.explanation_service import ExplanationService
from services.hybrid_detection import HybridDetectionService
from services.model_loader import ModelLoadingService


class PredictionService:
    def __init__(
        self,
        model_service: ModelLoadingService,
        explanation_service: ExplanationService,
        hybrid_service: HybridDetectionService,
    ):
        self.model_service = model_service
        self.explanation_service = explanation_service
        self.hybrid_service = hybrid_service

    def _manual_features(self, payload: dict[str, object]) -> pd.DataFrame:
        values = {name: np.nan for name in self.model_service.feature_names}
        values.update(
            {
                name: payload.get(name, np.nan)
                for name in (
                    "altitude_ft",
                    "ground_speed_kts",
                    "latitude",
                    "longitude",
                    "range_nm",
                )
            }
        )
        heading = payload.get("heading_deg")
        bearing = payload.get("bearing_deg")
        values["heading_sin"] = (
            np.sin(np.deg2rad(float(heading) % 360.0))
            if heading is not None else np.nan
        )
        values["heading_cos"] = (
            np.cos(np.deg2rad(float(heading) % 360.0))
            if heading is not None else np.nan
        )
        values["bearing_sin"] = (
            np.sin(np.deg2rad(float(bearing))) if bearing is not None else np.nan
        )
        values["bearing_cos"] = (
            np.cos(np.deg2rad(float(bearing))) if bearing is not None else np.nan
        )
        return pd.DataFrame([values], columns=self.model_service.feature_names)

    def predict_manual(self, payload: dict[str, object]) -> dict[str, object]:
        features = self._manual_features(payload)
        missing_fields = list(payload["_missing_fields"])
        if missing_fields:
            prediction = None
            decision_score = None
            anomaly_score = None
            isolation_forest_label = "Unknown"
            explanation = {
                "method": "not evaluated",
                "interpretation": "Isolation Forest was not evaluated because required manual measurements are missing.",
                "top_features": [],
            }
        else:
            scores = self.model_service.score_features(features)
            prediction = int(scores["predictions"][0])
            decision_score = float(scores["decision_scores"][0])
            anomaly_score = float(scores["anomaly_scores"][0])
            isolation_forest_label = "Anomaly" if prediction == -1 else "Normal"
            explanation = self.explanation_service.explain(features)
        threshold_validation, decision = self.hybrid_service.evaluate(
            payload, prediction, insufficient_data=bool(missing_fields)
        )
        final_prediction = decision["final_prediction"]
        final_label = {
            "ANOMALY": "Anomaly",
            "NORMAL": "Normal",
            "UNKNOWN": "Unknown",
        }[final_prediction]
        quality_flags = []
        if payload.get("altitude_ft") is not None and float(payload["altitude_ft"]) < 0:
            quality_flags.append("negative_altitude_requires_source_confirmation")
        if payload.get("ground_speed_kts") is not None and float(payload["ground_speed_kts"]) == 0:
            quality_flags.append("zero_ground_speed_may_be_valid_or_missing")
        if payload.get("heading_deg") is not None and float(payload["heading_deg"]) % 360.0 == 0:
            quality_flags.append("heading_encodes_north_or_zero_value")
        if payload.get("heading_deg") is not None and float(payload["heading_deg"]) == 360.0:
            quality_flags.append("heading_360_normalized_to_0_degrees")

        return {
            "aircraft_id": payload["aircraft_id"],
            "prediction": {
                "label": final_label,
                "is_anomaly": (
                    True if final_prediction == "ANOMALY"
                    else False if final_prediction == "NORMAL"
                    else None
                ),
                "scope": "This single observation only; it is not an aircraft-level classification.",
            },
            "decision": decision,
            "isolation_forest": {
                "prediction": isolation_forest_label,
                "prediction_value": prediction,
                "is_anomaly": prediction == -1 if prediction is not None else None,
                "decision_score": decision_score,
                "anomaly_score": anomaly_score,
                "decision_threshold": 0.0 if prediction is not None else None,
            },
            "threshold_validation": threshold_validation,
            "scores": {
                "decision_score": decision_score,
                "decision_score_direction": "Higher is more normal; values below zero are flagged as anomalies by this Isolation Forest.",
                "anomaly_score": anomaly_score,
                "anomaly_score_direction": "Higher is more anomalous; this is the negative of decision_score.",
            },
            "explanation": explanation,
            "context": {
                "statistical_anomaly": (
                    prediction == -1 if prediction is not None else None
                ),
                "data_quality_flags": quality_flags,
                "potentially_unusual_flight_behavior": "not_assessed; a statistical flag is not an operational conclusion",
            },
            "model_input": {
                "available_feature_count": int(features.notna().sum(axis=1).iloc[0]),
                "total_feature_count": len(self.model_service.feature_names),
                "missing_measurements": missing_fields,
                "imputed_features": [
                    name for name in self.model_service.feature_names
                    if pd.isna(features.iloc[0][name])
                ],
            },
        }