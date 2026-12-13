"""Configurable physical-domain checks and shared hybrid classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


class HybridDetectionService:
    def __init__(self, config_path: Path | None = None):
        path = config_path or ROOT / "threshold_config.json"
        self.config = json.loads(path.read_text(encoding="utf-8"))
        if self.config.get("schema_version") != 1 or not isinstance(
            self.config.get("rules"), dict
        ):
            raise ValueError(f"Invalid physical threshold configuration: {path}")
        for feature, rule in self.config["rules"].items():
            if (
                not isinstance(rule, dict)
                or rule.get("severity") not in {"critical", "warning"}
                or not isinstance(rule.get("unit"), str)
                or not isinstance(rule.get("reason"), str)
                or not isinstance(rule.get("basis"), str)
            ):
                raise ValueError(f"Invalid threshold rule for {feature!r}: {path}")
            minimum = rule.get("minimum")
            maximum = rule.get("maximum")
            if minimum is not None and maximum is not None and minimum > maximum:
                raise ValueError(f"Invalid bounds for threshold rule {feature!r}: {path}")

    def validate_thresholds(self, values: dict[str, Any]) -> dict[str, Any]:
        violations: list[dict[str, Any]] = []
        for feature, rule in self.config["rules"].items():
            if feature not in values or values[feature] is None:
                continue
            actual_value = float(values[feature])
            minimum = rule.get("minimum")
            maximum = rule.get("maximum")
            below_minimum = minimum is not None and actual_value < minimum
            above_maximum = maximum is not None and actual_value > maximum
            if not below_minimum and not above_maximum:
                continue
            violations.append(
                {
                    "feature": feature,
                    "actual_value": actual_value,
                    "threshold": {
                        "minimum": minimum,
                        "maximum": maximum,
                        "unit": rule["unit"],
                    },
                    "severity": rule["severity"],
                    "reason": rule["reason"],
                    "basis": rule["basis"],
                }
            )
        return {
            "threshold_violation": bool(violations),
            "critical_violation": any(
                item["severity"] == "critical" for item in violations
            ),
            "violations": violations,
            "status": "violation" if violations else "clear",
        }

    @staticmethod
    def classify(
        isolation_forest_prediction: int | None,
        threshold_validation: dict[str, Any],
        insufficient_data: bool = False,
    ) -> dict[str, Any]:
        if threshold_validation["critical_violation"]:
            final_prediction = "ANOMALY"
            severity = "critical"
            explanation = (
                "At least one measurement violates a configured physical-domain constraint."
            )
        elif isolation_forest_prediction == -1:
            final_prediction = "ANOMALY"
            severity = "high"
            explanation = (
                "The saved Isolation Forest classified this feature pattern as statistically unusual."
            )
        elif insufficient_data or isolation_forest_prediction is None:
            final_prediction = "UNKNOWN"
            severity = "unknown"
            explanation = (
                "There is insufficient usable data for a reliable Isolation Forest classification."
            )
        else:
            final_prediction = "NORMAL"
            severity = "none"
            explanation = (
                "The saved Isolation Forest did not flag this observation and no critical physical-domain constraint was violated."
            )
        if threshold_validation["violations"] and not threshold_validation["critical_violation"]:
            explanation += " A non-critical measurement-encoding warning is present."
        return {
            "final_prediction": final_prediction,
            "severity": severity,
            "explanation": explanation,
        }

    def evaluate(
        self,
        values: dict[str, Any],
        isolation_forest_prediction: int | None,
        insufficient_data: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        threshold_validation = self.validate_thresholds(values)
        decision = self.classify(
            isolation_forest_prediction,
            threshold_validation,
            insufficient_data,
        )
        return threshold_validation, decision

    def configuration_summary(self) -> dict[str, Any]:
        return {
            "rules": self.config["rules"],
            "unbounded_features": self.config.get("unbounded_features", {}),
        }
