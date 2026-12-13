"""Shared, leakage-aware preprocessing and dataset quality audit helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


TIMESTAMP_PARTS = ["year", "month", "day", "hour", "minute", "second"]
CORE_FEATURES = [
    "altitude_ft",
    "ground_speed_kts",
    "heading_sin",
    "heading_cos",
    "latitude",
    "longitude",
    "range_nm",
    "bearing_sin",
    "bearing_cos",
]
CONTEXT_FEATURES = ["data_age_sec", "altitude_is_gnss"]
TRAJECTORY_FEATURES = [
    "log_time_delta_seconds",
    "altitude_change_ft",
    "vertical_rate_fpm",
    "speed_change_kts",
    "heading_change_deg",
    "track_speed_kts",
    "ground_speed_discrepancy_kts",
]
FEATURE_SETS = {
    "core_7": CORE_FEATURES,
    "position_state": [
        "altitude_ft",
        "ground_speed_kts",
        "heading_sin",
        "heading_cos",
        "latitude",
        "longitude",
    ],
    "relative_position_state": [
        "altitude_ft",
        "ground_speed_kts",
        "heading_sin",
        "heading_cos",
        "range_nm",
        "bearing_sin",
        "bearing_cos",
    ],
    "context": CORE_FEATURES + CONTEXT_FEATURES,
    "trajectory": CORE_FEATURES + CONTEXT_FEATURES + TRAJECTORY_FEATURES,
}
NUMERIC_OBSERVATION_COLUMNS = [
    "altitude_ft",
    "ground_speed_kts",
    "heading_deg",
    "latitude",
    "longitude",
    "range_nm",
    "bearing_deg",
    "data_age_sec",
]


def build_timestamp(frame: pd.DataFrame) -> pd.Series:
    missing = [column for column in TIMESTAMP_PARTS if column not in frame]
    if missing:
        raise ValueError(f"Missing timestamp columns: {', '.join(missing)}")
    return pd.to_datetime(frame[TIMESTAMP_PARTS], errors="coerce")


def engineer_features(
    source: pd.DataFrame,
    max_trajectory_gap_seconds: float = 600.0,
) -> pd.DataFrame:
    """Add cyclic and past-only movement features without dropping observations."""
    frame = source.copy().reset_index(drop=True)
    frame["timestamp"] = build_timestamp(frame)
    for column in NUMERIC_OBSERVATION_COLUMNS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    heading = frame["heading_deg"] % 360.0
    bearing = frame["bearing_deg"]
    frame["heading_sin"] = np.sin(np.deg2rad(heading))
    frame["heading_cos"] = np.cos(np.deg2rad(heading))
    frame["bearing_sin"] = np.sin(np.deg2rad(bearing))
    frame["bearing_cos"] = np.cos(np.deg2rad(bearing))

    if "data_age_sec" in frame:
        frame.loc[frame["data_age_sec"] < 0, "data_age_sec"] = np.nan
    if "altitude_is_gnss" in frame:
        gnss = frame["altitude_is_gnss"]
        if pd.api.types.is_bool_dtype(gnss):
            frame["altitude_is_gnss"] = gnss.astype(float)
        else:
            normalized = gnss.astype("string").str.strip().str.lower()
            mapped = normalized.map({"true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0})
            frame["altitude_is_gnss"] = pd.to_numeric(mapped.fillna(gnss), errors="coerce")

    frame["_source_order"] = np.arange(len(frame))
    ordered = frame.sort_values(
        ["aircraft_id", "timestamp", "_source_order"], kind="mergesort"
    ).copy()
    grouped = ordered.groupby("aircraft_id", sort=False, dropna=False)
    elapsed = grouped["timestamp"].diff().dt.total_seconds()
    valid_interval = elapsed.gt(0) & elapsed.le(max_trajectory_gap_seconds)

    previous_altitude = grouped["altitude_ft"].shift()
    previous_speed = grouped["ground_speed_kts"].shift()
    previous_heading = grouped["heading_deg"].shift() % 360.0
    altitude_change = ordered["altitude_ft"] - previous_altitude
    speed_change = ordered["ground_speed_kts"] - previous_speed
    heading_change = (
        (ordered["heading_deg"] % 360.0 - previous_heading + 180.0) % 360.0
    ) - 180.0

    previous_latitude = grouped["latitude"].shift()
    previous_longitude = grouped["longitude"].shift()
    lat1 = np.deg2rad(previous_latitude)
    lat2 = np.deg2rad(ordered["latitude"])
    delta_lat = lat2 - lat1
    delta_lon = np.deg2rad(ordered["longitude"] - previous_longitude)
    haversine = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2.0) ** 2
    ).clip(0.0, 1.0)
    displacement_nm = 3440.065 * 2.0 * np.arcsin(np.sqrt(haversine))
    track_speed = displacement_nm / elapsed * 3600.0

    ordered["log_time_delta_seconds"] = np.log1p(elapsed.where(valid_interval))
    ordered["altitude_change_ft"] = altitude_change.where(valid_interval)
    ordered["vertical_rate_fpm"] = (altitude_change / elapsed * 60.0).where(valid_interval)
    ordered["speed_change_kts"] = speed_change.where(valid_interval)
    ordered["heading_change_deg"] = heading_change.where(valid_interval)
    ordered["track_speed_kts"] = track_speed.where(valid_interval)
    ordered["ground_speed_discrepancy_kts"] = (
        track_speed - ordered["ground_speed_kts"]
    ).where(valid_interval)
    return ordered.sort_values("_source_order", kind="mergesort").drop(columns="_source_order")


def prepare_source_data(
    source: pd.DataFrame,
    max_trajectory_gap_seconds: float = 600.0,
    retain_physical_violations: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Prepare source rows; optionally retain finite physical-domain violations for review."""
    required = ["aircraft_id", *NUMERIC_OBSERVATION_COLUMNS[:7], *TIMESTAMP_PARTS]
    missing = [column for column in required if column not in source]
    if missing:
        raise ValueError(f"Missing required source columns: {', '.join(missing)}")

    frame = source.copy().reset_index(drop=True)
    frame["timestamp"] = build_timestamp(frame)
    for column in NUMERIC_OBSERVATION_COLUMNS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    valid = frame["aircraft_id"].notna() & frame["timestamp"].notna()
    for column in NUMERIC_OBSERVATION_COLUMNS[:7]:
        valid &= np.isfinite(frame[column])
    if not retain_physical_violations:
        valid &= frame["latitude"].between(-90.0, 90.0)
        valid &= frame["longitude"].between(-180.0, 180.0)
        valid &= frame["ground_speed_kts"].ge(0.0)
        valid &= frame["heading_deg"].between(0.0, 360.0)
        valid &= frame["range_nm"].ge(0.0)
        valid &= frame["bearing_deg"].between(-180.0, 180.0)
    counts = {
        "input_rows": int(len(frame)),
        "excluded_structurally_invalid_rows": int((~valid).sum()),
        "retained_rows": int(valid.sum()),
        "retained_negative_altitude_rows": int((frame.loc[valid, "altitude_ft"] < 0).sum()),
        "retained_zero_ground_speed_rows": int((frame.loc[valid, "ground_speed_kts"] == 0).sum()),
        "retained_zero_heading_rows": int((frame.loc[valid, "heading_deg"] % 360 == 0).sum()),
        "retained_duplicate_aircraft_timestamp_rows": 0,
    }
    kept = frame.loc[valid].copy()
    duplicate_keys = kept.duplicated(["aircraft_id", "timestamp"], keep=False)
    counts["retained_duplicate_aircraft_timestamp_rows"] = int(duplicate_keys.sum())
    return engineer_features(kept, max_trajectory_gap_seconds), counts


def _column_profile(column_name: str, series: pd.Series) -> dict[str, Any]:
    profile: dict[str, Any] = {
        "dtype": str(series.dtype),
        "missing": int(series.isna().sum()),
        "unique": int(series.nunique(dropna=True)),
    }
    values = pd.to_numeric(series, errors="coerce").astype(float)
    coercion_failures = int((series.notna() & values.isna()).sum())
    if pd.api.types.is_numeric_dtype(series) or coercion_failures == 0:
        values = values.replace([np.inf, -np.inf], np.nan).dropna()
        profile["non_numeric_values"] = coercion_failures
        if len(values):
            quantiles = values.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
            iqr = quantiles.loc[0.75] - quantiles.loc[0.25]
            lower = quantiles.loc[0.25] - 1.5 * iqr
            upper = quantiles.loc[0.75] + 1.5 * iqr
            profile.update(
                {
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "zero_count": int((values == 0).sum()),
                    "negative_count": int((values < 0).sum()),
                    "q01": float(quantiles.loc[0.01]),
                    "q25": float(quantiles.loc[0.25]),
                    "median": float(quantiles.loc[0.5]),
                    "q75": float(quantiles.loc[0.75]),
                    "q99": float(quantiles.loc[0.99]),
                }
            )
            if column_name in NUMERIC_OBSERVATION_COLUMNS:
                profile["iqr_outlier_count"] = int(((values < lower) | (values > upper)).sum())
    else:
        profile["non_numeric_values"] = coercion_failures
        profile["top_values"] = {
            str(key): int(value) for key, value in series.value_counts(dropna=False).head(10).items()
        }
    return profile


def audit_csv(path: Path) -> dict[str, Any]:
    frame = pd.read_csv(path, low_memory=False)
    result: dict[str, Any] = {
        "file": path.name,
        "rows": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "column_names": frame.columns.tolist(),
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "missing_cells": int(frame.isna().sum().sum()),
        "missing_by_column": {
            str(column): int(count)
            for column, count in frame.isna().sum().items()
            if count
        },
        "aircraft_id": {
            "missing": int(frame["aircraft_id"].isna().sum()) if "aircraft_id" in frame else None,
            "unique": int(frame["aircraft_id"].nunique()) if "aircraft_id" in frame else None,
        },
        "columns": {
            str(column): _column_profile(str(column), frame[column])
            for column in frame.columns
        },
    }
    if all(column in frame for column in TIMESTAMP_PARTS):
        timestamps = build_timestamp(frame)
        timestamp_frame = pd.DataFrame(
            {"aircraft_id": frame["aircraft_id"], "timestamp": timestamps}
        )
        sorted_frame = timestamp_frame.sort_values(
            ["aircraft_id", "timestamp"], kind="mergesort"
        )
        sorted_deltas = sorted_frame.groupby("aircraft_id", dropna=False)["timestamp"].diff()
        interval_seconds = sorted_deltas.dt.total_seconds().dropna()
        result["timestamps"] = {
            "invalid": int(timestamps.isna().sum()),
            "min": str(timestamps.min()),
            "max": str(timestamps.max()),
            "monotonic_in_file": bool(timestamps.is_monotonic_increasing),
            "duplicate_aircraft_timestamp_rows": int(
                timestamp_frame.duplicated(["aircraft_id", "timestamp"], keep=False).sum()
            ),
            "distinct_timestamp_collisions": int(
                (timestamp_frame.duplicated(["aircraft_id", "timestamp"], keep=False)
                 & ~frame.duplicated(keep=False)).sum()
            ),
            "nonpositive_sorted_aircraft_intervals": int((sorted_deltas <= pd.Timedelta(0)).sum()),
            "intervals_over_600_seconds": int((interval_seconds > 600.0).sum()),
            "interval_seconds_quantiles": {
                str(int(quantile * 100)): float(value)
                for quantile, value in interval_seconds.quantile(
                    [0.01, 0.25, 0.5, 0.75, 0.99]
                ).items()
            },
        }

    measurement_rules = {
        "altitude_negative": ("altitude_ft", lambda values: values < 0),
        "ground_speed_zero": ("ground_speed_kts", lambda values: values == 0),
        "ground_speed_negative": ("ground_speed_kts", lambda values: values < 0),
        "heading_zero_or_north": ("heading_deg", lambda values: values % 360 == 0),
        "heading_360_encoding": ("heading_deg", lambda values: values == 360),
        "heading_out_of_range": ("heading_deg", lambda values: (values < 0) | (values > 360)),
        "latitude_out_of_range": ("latitude", lambda values: (values < -90) | (values > 90)),
        "longitude_out_of_range": ("longitude", lambda values: (values < -180) | (values > 180)),
        "range_negative": ("range_nm", lambda values: values < 0),
        "bearing_out_of_range": ("bearing_deg", lambda values: (values < -180) | (values > 180)),
        "data_age_negative": ("data_age_sec", lambda values: values < 0),
        "data_age_over_10_seconds": ("data_age_sec", lambda values: values > 10),
        "data_age_over_60_seconds": ("data_age_sec", lambda values: values > 60),
    }
    result["measurement_checks"] = {
        name: int(rule(pd.to_numeric(frame[column], errors="coerce")).sum())
        for name, (column, rule) in measurement_rules.items()
        if column in frame
    }
    result["prediction_columns_are_not_ground_truth"] = any(
        column in frame.columns
        for column in ("prediction", "anomaly_prediction", "label", "anomaly_label")
    )
    return result


def write_data_quality_reports(root: Path, report_dir: Path) -> dict[str, Any]:
    """Audit every root-level CSV and write machine-readable and human-readable reports."""
    reports = [audit_csv(path) for path in sorted(root.glob("*.csv"))]
    report_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "scope": "All root-level CSV files; no source observations are modified or removed.",
        "ground_truth_labels_available": False,
        "label_caveat": (
            "Prediction and anomaly_label columns in derived CSVs are model outputs, "
            "not independent ground-truth labels."
        ),
        "datasets": reports,
    }
    (report_dir / "data_quality_report.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    lines = [
        "# ADS-B Data Quality Audit",
        "",
        "All root-level CSV files were inspected. No input files or rows were modified.",
        "Prediction columns in derived files are model-generated and are not ground truth.",
        "",
        "## Dataset Summary",
        "",
        "| File | Rows | Columns | Missing cells | Exact duplicate rows | Aircraft |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        lines.append(
            f"| {report['file']} | {report['rows']} | {report['column_count']} | "
            f"{report['missing_cells']} | {report['exact_duplicate_rows']} | "
            f"{report['aircraft_id']['unique']} |"
        )
    for report in reports:
        lines.extend(["", f"## {report['file']}", ""])
        if "timestamps" in report:
            lines.append(f"Timestamp audit: `{json.dumps(report['timestamps'], sort_keys=True)}`")
            lines.append("")
        lines.append(f"Measurement checks: `{json.dumps(report['measurement_checks'], sort_keys=True)}`")
        lines.extend(
            [
                "",
                "| Column | Type | Missing | Unique | Min | Median | Max | IQR outliers |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for column, profile in report["columns"].items():
            lines.append(
                f"| {column} | {profile['dtype']} | {profile['missing']} | {profile['unique']} | "
                f"{profile.get('min', 'n/a')} | {profile.get('median', 'n/a')} | "
                f"{profile.get('max', 'n/a')} | {profile.get('iqr_outlier_count', 'n/a')} |"
            )
    (report_dir / "data_quality_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload