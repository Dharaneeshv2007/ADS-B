"""Cached historical observation predictions and aircraft-level summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.adsb_preprocessing import prepare_source_data
from services.hybrid_detection import HybridDetectionService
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
    def __init__(
        self,
        dataset_path: Path,
        model_service: ModelLoadingService,
        hybrid_service: HybridDetectionService,
    ):
        self.dataset_path = Path(dataset_path)
        if not self.dataset_path.is_file():
            raise FileNotFoundError(f"Historical ADS-B dataset not found: {self.dataset_path}")
        self.model_service = model_service
        self.hybrid_service = hybrid_service
        raw = pd.read_csv(self.dataset_path, low_memory=False)
        raw["source_row_number"] = np.arange(len(raw))
        raw["_raw_data_age_sec"] = pd.to_numeric(raw.get("data_age_sec"), errors="coerce")
        trajectory_gap = float(
            model_service.metadata.get("features", {}).get("trajectory_gap_seconds", 600.0)
        )
        prepared, self.preprocessing_counts = prepare_source_data(
            raw,
            max_trajectory_gap_seconds=trajectory_gap,
            retain_physical_violations=True,
        )
        scores = model_service.score_features(prepared)
        evaluations = [
            hybrid_service.evaluate(row, int(prediction))
            for row, prediction in zip(
                prepared.to_dict(orient="records"), scores["predictions"]
            )
        ]
        prepared["_if_prediction"] = scores["predictions"]
        prepared["_threshold_validation"] = [
            threshold_result for threshold_result, _ in evaluations
        ]
        prepared["_decision"] = [decision for _, decision in evaluations]
        prepared["_prediction"] = [
            -1 if decision["final_prediction"] == "ANOMALY"
            else 0 if decision["final_prediction"] == "UNKNOWN"
            else 1
            for _, decision in evaluations
        ]
        prepared["_decision_score"] = scores["decision_scores"]
        prepared["_anomaly_score"] = scores["anomaly_scores"]
        self._observations = prepared

    def is_ready(self) -> bool:
        return not self._observations.empty

    def dashboard_summary(self, recent_limit: int = 8) -> dict[str, Any]:
        total = len(self._observations)
        anomalous = self._observations["_prediction"].eq(-1)
        anomaly_count = int(anomalous.sum())
        normal_count = int(self._observations["_prediction"].eq(1).sum())
        unknown_count = int(self._observations["_prediction"].eq(0).sum())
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
            "source": "hybrid predictions over the cached historical dataset",
            "ground_truth_labels_available": False,
            "total_observations": total,
            "unique_aircraft": int(self._observations["aircraft_id"].nunique()),
            "normal_observations": normal_count,
            "anomalous_observations": anomaly_count,
            "unknown_observations": unknown_count,
            "anomaly_percentage": (
                anomaly_count / (normal_count + anomaly_count) * 100.0
                if normal_count + anomaly_count else 0.0
            ),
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

    def _observation_record(self, row: pd.Series) -> dict[str, Any]:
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

        model_prediction = int(row["_if_prediction"])
        decision = row["_decision"]
        final_prediction = decision["final_prediction"]
        final_label = {
            "ANOMALY": "Anomaly",
            "NORMAL": "Normal",
            "UNKNOWN": "Unknown",
        }[final_prediction]
        return {
            "observation_id": int(row["source_row_number"]),
            "timestamp": timestamp.isoformat() if pd.notna(timestamp) else None,
            "prediction": final_label,
            "is_anomaly": (
                True if final_prediction == "ANOMALY"
                else False if final_prediction == "NORMAL"
                else None
            ),
            "scores": {
                "decision_score": float(row["_decision_score"]),
                "anomaly_score": float(row["_anomaly_score"]),
            },
            "isolation_forest": {
                "prediction": "Anomaly" if model_prediction == -1 else "Normal",
                "prediction_value": model_prediction,
                "is_anomaly": model_prediction == -1,
                "decision_score": float(row["_decision_score"]),
                "anomaly_score": float(row["_anomaly_score"]),
                "decision_threshold": 0.0,
            },
            "threshold_validation": row["_threshold_validation"],
            "decision": decision,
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
        anomaly_count = sum(item["is_anomaly"] is True for item in observations)
        total = len(observations)
        return {
            "aircraft_id": _normalize_id(aircraft_id),
            "observation_count": total,
            "anomaly_frequency": {
                "anomalous_observations": anomaly_count,
                "total_observations": total,
                "unknown_observations": sum(
                    item["prediction"] == "Unknown" for item in observations
                ),
                "evaluated_observations": sum(
                    item["prediction"] != "Unknown" for item in observations
                ),
                "rate": (
                    anomaly_count
                    / sum(item["prediction"] != "Unknown" for item in observations)
                    if any(item["prediction"] != "Unknown" for item in observations)
                    else 0.0
                ),
            },
            "observations": observations,
        }

    def analyze(self, aircraft_id: str, top_n: int = 5) -> dict[str, Any]:
        history = self.history(aircraft_id)
        observations = history["observations"]
        anomalous = [item for item in observations if item["prediction"] == "Anomaly"]
        normal = [item for item in observations if item["prediction"] == "Normal"]
        unknown = [item for item in observations if item["prediction"] == "Unknown"]
        suspicious = sorted(observations, key=lambda item: item["scores"]["anomaly_score"], reverse=True)[:top_n]
        rows = self._rows_for(aircraft_id)
        behavior = self._behavior_analysis(rows)
        fingerprint = self._behavior_fingerprint(rows)
        risk = self._monitoring_priority(rows, history["anomaly_frequency"])
        anomaly_count = len(anomalous)
        if anomaly_count:
            assessment = (
                f"{anomaly_count} of {len(observations)} observations were flagged; "
                "review those records individually. No aircraft-level classification is made."
            )
        else:
            assessment = "No anomalous observations were flagged in the available history."
        if unknown:
            assessment += f" {len(unknown)} observations had insufficient data and remain unknown."

        explained_anomalous = []
        for item in anomalous:
            record = dict(item)
            record["model_explanation"] = self._observation_explanation(rows, int(item["observation_id"]))
            record["aviation_interpretation"] = {
                "status": "review_only",
                "note": "Model sensitivity and unusual measurements do not establish operational cause or danger.",
            }
            explained_anomalous.append(record)

        return {
            "aircraft_id": history["aircraft_id"],
            "historical_assessment": {"type": "observation_frequency_summary", "summary": assessment, "aircraft_level_classification": None},
            "anomaly_frequency": history["anomaly_frequency"],
            "behavior_analysis": behavior,
            "behavior_fingerprint": fingerprint,
            "monitoring_priority": risk,
            "anomaly_event_timeline": [{"timestamp": item["timestamp"], "is_anomaly": item["is_anomaly"], "anomaly_score": item["scores"]["anomaly_score"], "observation_id": item["observation_id"]} for item in observations],
            "anomalous_timestamps": [item["timestamp"] for item in anomalous],
            "normal_observations": normal,
            "anomalous_observations": explained_anomalous,
            "unknown_observations": unknown,
            "most_suspicious_observations": suspicious,
            "observations": observations,
        }

    @staticmethod
    def _safe_median(series: pd.Series) -> float | None:
        values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        return _json_number(values.median()) if not values.empty else None

    @staticmethod
    def _robust_profile(series: pd.Series) -> dict[str, float | None]:
        values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            return {"min": None, "q25": None, "median": None, "q75": None, "max": None}
        q = values.quantile([0.25, 0.5, 0.75])
        return {"min": _json_number(values.min()), "q25": _json_number(q.loc[0.25]), "median": _json_number(q.loc[0.5]), "q75": _json_number(q.loc[0.75]), "max": _json_number(values.max())}

    def _observation_explanation(self, rows: pd.DataFrame, source_row_number: int) -> dict[str, Any]:
        matching = rows.loc[rows["source_row_number"] == source_row_number]
        if matching.empty:
            return {"method": "not_available", "top_features": []}
        row = matching.iloc[0]
        features = pd.DataFrame([{name: row.get(name, np.nan) for name in self.model_service.feature_names}], columns=self.model_service.feature_names)
        actual = self.model_service.score_features(features)
        reference = np.asarray(self.model_service.imputer.statistics_, dtype=float)
        explanations = []
        for position, name in enumerate(self.model_service.feature_names):
            value = pd.to_numeric(features.iloc[0][name], errors="coerce")
            if pd.isna(value) or not np.isfinite(float(value)):
                continue
            perturbed = features.copy()
            perturbed.iloc[0, position] = reference[position]
            perturbed_score = float(self.model_service.score_features(perturbed)["anomaly_scores"][0])
            delta = float(actual["anomaly_scores"][0]) - perturbed_score
            explanations.append({"feature": name, "observed_value": float(value), "training_median_reference": float(reference[position]), "anomaly_score_delta": delta})
        explanations.sort(key=lambda item: abs(item["anomaly_score_delta"]), reverse=True)
        return {"method": "one-feature-at-a-time training-median replacement", "top_features": explanations[:7], "caveat": "Local sensitivity, not causal or additive attribution."}

    def _behavior_analysis(self, rows: pd.DataFrame) -> dict[str, Any]:
        ordered = rows.sort_values(["timestamp", "source_row_number"], kind="mergesort")
        def summarize(column: str, unit: str) -> dict[str, Any]:
            values = pd.to_numeric(ordered[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if values.empty:
                return {"available": False, "count": 0, "unit": unit}
            magnitude = values.abs()
            threshold = float(magnitude.quantile(0.95))
            return {"available": True, "count": int(len(values)), "unit": unit, "median": _json_number(values.median()), "p95_absolute": _json_number(threshold), "max_absolute": _json_number(magnitude.max()), "top_observation_count": int(magnitude.ge(threshold).sum())}
        anomalies = ordered["_prediction"].eq(-1)
        geo = ordered.loc[anomalies & ordered["latitude"].notna() & ordered["longitude"].notna(), ["latitude", "longitude"]].copy()
        clusters = []
        if not geo.empty:
            geo = geo.assign(_lat=geo["latitude"].round(1), _lon=geo["longitude"].round(1))
            for (lat, lon), count in geo.groupby(["_lat", "_lon"]).size().sort_values(ascending=False).head(5).items():
                if int(count) >= 2:
                    clusters.append({"latitude_bucket": float(lat), "longitude_bucket": float(lon), "anomalous_observations": int(count)})
        return {"method": "Consecutive observations within the saved 600-second trajectory gap", "unusual_altitude_changes": summarize("altitude_change_ft", "ft per interval"), "sudden_speed_changes": summarize("speed_change_kts", "kt per interval"), "unexpected_heading_changes": summarize("heading_change_deg", "degrees per interval"), "geographic_movement": summarize("track_speed_kts", "kt between positions"), "geographic_anomaly_clusters": clusters, "repeated_suspicious_observations": int(anomalies.sum()), "trajectory_inconsistency": "Track and source-speed differences are available through track_speed_kts and ground_speed_discrepancy_kts; this summary does not prove an inconsistency."}

    def _behavior_fingerprint(self, rows: pd.DataFrame) -> dict[str, Any]:
        enough_history = len(rows) >= 5
        altitude = self._robust_profile(rows["altitude_ft"])
        speed = self._robust_profile(rows["ground_speed_kts"])
        headings = pd.to_numeric(rows["heading_deg"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        latest = rows.sort_values(["timestamp", "source_row_number"], kind="mergesort").iloc[-1]

        def compare_overall(column: str, value: Any) -> dict[str, Any]:
            values = pd.to_numeric(self._observations[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            observed = _json_number(value)
            if observed is None or values.empty:
                return {"latest_value": observed, "available": False}
            median = float(values.median())
            mad = float((values - median).abs().median())
            robust_z = (observed - median) / (1.4826 * mad) if mad > 0 else None
            return {"latest_value": observed, "training_median": _json_number(median), "robust_z_vs_training": _json_number(robust_z), "training_percentile": _json_number(float(values.le(observed).mean() * 100.0)), "available": True}

        if enough_history:
            aircraft_altitude = float(rows["altitude_ft"].median())
            aircraft_speed = float(rows["ground_speed_kts"].median())
            altitude_mad = float((rows["altitude_ft"] - aircraft_altitude).abs().median())
            speed_mad = float((rows["ground_speed_kts"] - aircraft_speed).abs().median())
            individual = {"available": True, "minimum_observations_required": 5, "altitude_robust_z": _json_number((float(latest["altitude_ft"])-aircraft_altitude)/(1.4826*altitude_mad) if altitude_mad > 0 else None), "speed_robust_z": _json_number((float(latest["ground_speed_kts"])-aircraft_speed)/(1.4826*speed_mad) if speed_mad > 0 else None)}
        else:
            individual = {"available": False, "minimum_observations_required": 5, "reason": "Insufficient historical observations for an individual aircraft profile."}
        return {"status": "estimated statistical fingerprint, not a flight phase or safety classification", "sufficient_history": enough_history, "observation_count": int(len(rows)), "typical_altitude_range": altitude, "typical_speed_range": speed, "typical_heading_deg": self._safe_median(headings), "heading_span_deg": _json_number(((headings.max()-headings.min()) % 360.0)) if len(headings) >= 2 else None, "typical_flight_behavior": {"median_altitude_change_ft": self._safe_median(rows["altitude_change_ft"]), "median_speed_change_kts": self._safe_median(rows["speed_change_kts"]), "median_circular_heading_change_deg": self._safe_median(rows["heading_change_deg"]), "median_track_speed_kts": self._safe_median(rows["track_speed_kts"])}, "latest_vs_individual_profile": individual, "latest_vs_overall_training_distribution": {"altitude_ft": compare_overall("altitude_ft", latest["altitude_ft"]), "ground_speed_kts": compare_overall("ground_speed_kts", latest["ground_speed_kts"]), "heading_deg": compare_overall("heading_deg", latest["heading_deg"])}}

    def _monitoring_priority(self, rows: pd.DataFrame, frequency: dict[str, Any]) -> dict[str, Any]:
        scores = pd.to_numeric(rows["_anomaly_score"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        anomaly_component = 40.0 * float(scores.max() / max(float(scores.abs().max()), 1.0)) if not scores.empty else 0.0
        repeat_component = 30.0 * float(frequency["rate"])
        movement = pd.concat([rows["altitude_change_ft"].abs(), rows["speed_change_kts"].abs(), rows["heading_change_deg"].abs()], ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna()
        movement_component = 20.0 * float(movement.quantile(0.95) / max(float(movement.max()), 1.0)) if not movement.empty else 0.0
        quality_flags = sum(len(self._observation_record(row)["data_quality_flags"]) for _, row in rows.iterrows())
        reliability_component = 10.0 * (1.0 - min(quality_flags / max(len(rows) * 4, 1), 1.0))
        priority_score = round(min(100.0, anomaly_component + repeat_component + movement_component + reliability_component), 1)
        priority = "High" if priority_score >= 70.0 else "Elevated" if priority_score >= 35.0 else "Low"
        return {"label": priority, "priority_index_0_100": priority_score, "scope": "Interpretable monitoring priority only; not a validated aviation safety risk score", "rules": {"max_anomaly_score": "up to 40 points", "repeated_anomaly_rate": "up to 30 points", "unusual_movement_magnitude": "up to 20 points", "data_reliability": "up to 10 points; fewer source-quality flags add more points", "thresholds": "Low 0-34.9, Elevated 35-69.9, High 70-100"}, "components": {"anomaly_component": round(anomaly_component, 1), "repeat_component": round(repeat_component, 1), "movement_component": round(movement_component, 1), "reliability_component": round(reliability_component, 1)}}

    def pattern_discovery(self) -> dict[str, Any]:
        anomalous = self._observations.loc[self._observations["_prediction"].eq(-1)]
        if anomalous.empty:
            return {"status": "No model-anomalous observations found", "frequently_anomalous_features": [], "common_anomaly_combinations": [], "repeated_unusual_aircraft": [], "time_patterns": [], "geographic_clusters": []}
        frequently = [{"feature": "model_anomaly_label", "count": int(len(anomalous)), "share_of_anomalies": 1.0}]
        for column in ["altitude_change_ft", "speed_change_kts", "heading_change_deg", "track_speed_kts"]:
            absolute = anomalous[column].abs().dropna()
            if not absolute.empty:
                threshold = float(absolute.quantile(0.95))
                count = int(absolute.ge(threshold).sum())
                frequently.append({"feature": column, "count": count, "share_of_anomalies": count / len(anomalous)})
        by_hour = anomalous["timestamp"].dt.hour.value_counts().sort_index()
        repeated = self._observations.groupby("aircraft_id")["_prediction"].agg(["count", lambda values: int(values.eq(-1).sum())]).reset_index()
        repeated.columns = ["aircraft_id", "observation_count", "anomalous_observation_count"]
        repeated = repeated.loc[repeated["anomalous_observation_count"].ge(2)].sort_values("anomalous_observation_count", ascending=False).head(20)
        repeated_list = [{"aircraft_id": _normalize_id(row.aircraft_id), "observation_count": int(row.observation_count), "anomalous_observation_count": int(row.anomalous_observation_count)} for row in repeated.itertuples(index=False)]
        geo = anomalous.dropna(subset=["latitude", "longitude"]).assign(_lat=lambda frame: frame["latitude"].round(1), _lon=lambda frame: frame["longitude"].round(1))
        geographic_clusters = []
        if not geo.empty:
            for (lat, lon), count in geo.groupby(["_lat", "_lon"]).size().sort_values(ascending=False).head(20).items():
                if int(count) >= 2:
                    geographic_clusters.append({"latitude_bucket": float(lat), "longitude_bucket": float(lon), "anomalous_observations": int(count)})
        return {"status": "Descriptive model-output patterns; no ground-truth validation", "frequently_anomalous_features": sorted(frequently, key=lambda item: item["count"], reverse=True), "common_anomaly_combinations": "Computed combinations require repeated comparable feature availability; use frequently_anomalous_features as the supported summary.", "repeated_unusual_aircraft": repeated_list, "time_patterns": [{"hour_utc": int(hour), "anomalous_observations": int(count)} for hour, count in by_hour.items()], "geographic_clusters": geographic_clusters}

    def export_aircraft_csv(self, aircraft_id: str) -> str:
        import io
        rows = self._rows_for(aircraft_id)
        columns = ["timestamp", "aircraft_id", "altitude_ft", "ground_speed_kts", "heading_deg", "latitude", "longitude", "range_nm", "bearing_deg", "altitude_change_ft", "speed_change_kts", "heading_change_deg", "track_speed_kts", "_decision_score", "_anomaly_score", "_prediction"]
        output = rows.loc[:, [column for column in columns if column in rows.columns]].copy()
        output["timestamp"] = output["timestamp"].map(lambda value: value.isoformat() if pd.notna(value) else "")
        if "_prediction" in output:
            output["model_label"] = output["_prediction"].map({-1: "Anomaly", 1: "Normal"})
        stream = io.StringIO()
        output.to_csv(stream, index=False)
        return stream.getvalue()