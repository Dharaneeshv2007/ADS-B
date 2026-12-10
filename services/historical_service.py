"""Cached historical observation predictions and aircraft-level summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adsb_preprocessing import prepare_source_data
from services.model_loader import ModelLoadingService


class AircraftNotFoundError(LookupError):
    """Raised when no usable historical rows exist for the requested identifier."""


def _normalize_id(value: Any) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
        return str(int(value))
    text = str(value).strip()
    if text.isdigit():
        return str(int(text))
    return text


def _json_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if np.isfinite(number) else None


class HistoricalAnalysisService:
    def __init__(self, dataset_path: Path, model_service: ModelLoadingService):
        self.dataset_path = Path(dataset_path)
        if not self.dataset_path.is_file():
            raise FileNotFoundError(f"Historical ADS-B dataset not found: {self.dataset_path}")
        self.model_service = model_service
        raw = pd.read_csv(self.dataset_path, low_memory=False)
        raw["source_row_number"] = np.arange(len(raw))
        raw["_raw_data_age_sec"] = pd.to_numeric(raw.get("data_age_sec"), errors="coerce")
        trajectory_gap = float(
            model_service.metadata.get("features", {}).get("trajectory_gap_seconds", 600.0)
        )
        prepared, self.preprocessing_counts = prepare_source_data(
            raw, max_trajectory_gap_seconds=trajectory_gap
        )
        scores = model_service.score_features(prepared)
        prepared["_prediction"] = scores["predictions"]
        prepared["_decision_score"] = scores["decision_scores"]
        prepared["_anomaly_score"] = scores["anomaly_scores"]
        self._observations = prepared

    def is_ready(self) -> bool:
        return not self._observations.empty

    def dashboard_summary(self, recent_limit: int = 8) -> dict[str, Any]:
        total = len(self._observations)
        anomalous = self._observations["_prediction"].eq(-1)
        anomaly_count = int(anomalous.sum())
        recent_rows = self._observations.loc[anomalous].sort_values(
            ["timestamp", "_anomaly_score"], ascending=[False, False], kind="mergesort"
        ).head(recent_limit)
        recent_suspicious = [
            {
                "aircraft_id": _normalize_id(row["aircraft_id"]),
                "timestamp": row["timestamp"].isoformat(),
                "anomaly_score": float(row["_anomaly_score"]),
                "decision_score": float(row["_decision_score"]),
                "altitude_ft": _json_number(row.get("altitude_ft")),
                "ground_speed_kts": _json_number(row.get("ground_speed_kts")),
                "latitude": _json_number(row.get("latitude")),
                "longitude": _json_number(row.get("longitude")),
            }
            for _, row in recent_rows.iterrows()
        ]
        timestamps = self._observations["timestamp"]
        return {
            "source": "saved-model predictions over the cached historical dataset",
            "ground_truth_labels_available": False,
            "total_observations": total,
            "unique_aircraft": int(self._observations["aircraft_id"].nunique()),
            "normal_observations": total - anomaly_count,
            "anomalous_observations": anomaly_count,
            "anomaly_percentage": anomaly_count / total * 100.0 if total else 0.0,
            "dataset_period": {
                "start": timestamps.min().isoformat() if total else None,
                "end": timestamps.max().isoformat() if total else None,
                "label": "latest records in the source dataset, not live traffic",
            },
            "recent_suspicious_observations": recent_suspicious,
        }

    def _rows_for(self, aircraft_id: str) -> pd.DataFrame:
        key = _normalize_id(aircraft_id)
        mask = self._observations["aircraft_id"].map(_normalize_id).eq(key)
        rows = self._observations.loc[mask].sort_values(
            ["timestamp", "source_row_number"], kind="mergesort"
        )
        if rows.empty:
            raise AircraftNotFoundError(key)
        return rows

    @staticmethod
    def _observation_record(row: pd.Series) -> dict[str, Any]:
        timestamp = row["timestamp"]
        heading = _json_number(row.get("heading_deg"))
        ground_speed = _json_number(row.get("ground_speed_kts"))
        altitude = _json_number(row.get("altitude_ft"))
        data_age = _json_number(row.get("_raw_data_age_sec"))
        quality_flags = []
        if altitude is not None and altitude < 0:
            quality_flags.append("negative_altitude_requires_source_confirmation")
        if ground_speed == 0:
            quality_flags.append("zero_ground_speed_may_be_valid_or_missing")
        if heading is not None and heading % 360.0 == 0:
            quality_flags.append("heading_encodes_north_or_zero_value")
        if heading == 360.0:
            quality_flags.append("heading_360_normalized_to_0_degrees")
        if data_age is not None and data_age < 0:
            quality_flags.append("negative_data_age_was_imputed_for_model_input")
        if data_age is not None and data_age > 10:
            quality_flags.append("stale_data_age_over_10_seconds")

        return {
            "observation_id": int(row["source_row_number"]),
            "timestamp": timestamp.isoformat() if pd.notna(timestamp) else None,
            "prediction": "Anomaly" if int(row["_prediction"]) == -1 else "Normal",
            "is_anomaly": int(row["_prediction"]) == -1,
            "scores": {
                "decision_score": float(row["_decision_score"]),
                "anomaly_score": float(row["_anomaly_score"]),
            },
            "features": {
                "altitude_ft": altitude,
                "ground_speed_kts": ground_speed,
                "heading_deg": heading,
                "latitude": _json_number(row.get("latitude")),
                "longitude": _json_number(row.get("longitude")),
                "range_nm": _json_number(row.get("range_nm")),
                "bearing_deg": _json_number(row.get("bearing_deg")),
            },
            "data_quality_flags": quality_flags,
        }

    def history(self, aircraft_id: str) -> dict[str, Any]:
        rows = self._rows_for(aircraft_id)
        observations = [self._observation_record(row) for _, row in rows.iterrows()]
        anomaly_count = sum(item["is_anomaly"] for item in observations)
        total = len(observations)
        return {
            "aircraft_id": _normalize_id(aircraft_id),
            "observation_count": total,
            "anomaly_frequency": {
                "anomalous_observations": anomaly_count,
                "total_observations": total,
                "rate": anomaly_count / total if total else 0.0,
            },
            "observations": observations,
        }

    def analyze(self, aircraft_id: str, top_n: int = 5) -> dict[str, Any]:
        history = self.history(aircraft_id)
        observations = history["observations"]
        anomalous = [item for item in observations if item["is_anomaly"]]
        normal = [item for item in observations if not item["is_anomaly"]]
        suspicious = sorted(
            observations,
            key=lambda item: item["scores"]["anomaly_score"],
            reverse=True,
        )[:top_n]
        anomaly_count = len(anomalous)
        if anomaly_count == 0:
            assessment = "No anomalous observations were flagged in the available history."
        else:
            assessment = (
                f"{anomaly_count} of {len(observations)} observations were flagged; "
                "review those records individually. No aircraft-level anomaly classification is made."
            )
        return {
            "aircraft_id": history["aircraft_id"],
            "historical_assessment": {
                "type": "observation_frequency_summary",
                "summary": assessment,
                "aircraft_level_classification": None,
            },
            "anomaly_frequency": history["anomaly_frequency"],
            "anomalous_timestamps": [item["timestamp"] for item in anomalous],
            "normal_observations": normal,
            "anomalous_observations": anomalous,
            "most_suspicious_observations": suspicious,
            "observations": observations,
        }