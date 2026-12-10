"""Local model-sensitivity explanations using the saved Isolation Forest."""

from __future__ import annotations

import numpy as np
import pandas as pd

from services.model_loader import ModelLoadingService


class ExplanationService:
    def __init__(self, model_service: ModelLoadingService):
        self.model_service = model_service

    def explain(self, features: pd.DataFrame, limit: int = 7) -> dict[str, object]:
        """Compare the actual score with one-feature-at-training-median perturbations."""
        actual = features.loc[:, self.model_service.feature_names].copy()
        actual_scores = self.model_service.score_features(actual)
        actual_anomaly_score = float(actual_scores["anomaly_scores"][0])
        reference_values = np.asarray(self.model_service.imputer.statistics_, dtype=float)
        explanations: list[dict[str, object]] = []

        for position, feature_name in enumerate(self.model_service.feature_names):
            value = pd.to_numeric(actual.iloc[0][feature_name], errors="coerce")
            if pd.isna(value) or not np.isfinite(float(value)):
                continue
            reference = actual.copy()
            reference.iloc[0, position] = reference_values[position]
            reference_score = float(
                self.model_service.score_features(reference)["anomaly_scores"][0]
            )
            delta = actual_anomaly_score - reference_score
            explanations.append(
                {
                    "feature": feature_name,
                    "observed_value": float(value),
                    "training_median_reference": float(reference_values[position]),
                    "anomaly_score_if_feature_were_at_reference": reference_score,
                    "anomaly_score_delta": float(delta),
                    "direction": (
                        "observed value raises anomaly score versus reference"
                        if delta > 0
                        else "observed value lowers anomaly score versus reference"
                        if delta < 0
                        else "no score change versus reference"
                    ),
                }
            )

        explanations.sort(key=lambda item: abs(float(item["anomaly_score_delta"])), reverse=True)
        return {
            "method": "one-feature-at-a-time replacement with the training-fitted median followed by the actual saved model",
            "interpretation": "Score sensitivity only. Effects are not additive or causal, and correlated features can interact.",
            "top_features": explanations[:limit],
        }