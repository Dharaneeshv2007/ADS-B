"""Strict JSON validation for manual aircraft predictions."""

from __future__ import annotations

import math
from typing import Any


class APIError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or {}


MANUAL_BOUNDS = {
    "altitude_ft": (-2000.0, 60000.0),
    "ground_speed_kts": (0.0, 1000.0),
    "heading_deg": (0.0, 360.0),
    "latitude": (-90.0, 90.0),
    "longitude": (-180.0, 180.0),
    "range_nm": (0.0, 10000.0),
    "bearing_deg": (-180.0, 180.0),
}


def _validate_aircraft_id(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        raise APIError("invalid_aircraft_id", "aircraft_id must be a non-empty identifier", 422)
    if isinstance(value, int):
        normalized = str(value)
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise APIError("invalid_aircraft_id", "Numeric aircraft_id values must be finite integers", 422)
        normalized = str(int(value))
    else:
        normalized = str(value).strip()
    if not normalized or len(normalized) > 64:
        raise APIError("invalid_aircraft_id", "aircraft_id must contain 1 to 64 characters", 422)
    return normalized


def validate_manual_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise APIError("invalid_json_body", "Request body must be a JSON object", 400)
    required = {"aircraft_id", *MANUAL_BOUNDS}
    missing = sorted(required - payload.keys())
    unknown = sorted(payload.keys() - required)
    if missing:
        raise APIError("missing_fields", "Required fields are missing", 400, {"fields": missing})
    if unknown:
        raise APIError("unknown_fields", "Unexpected fields are not accepted", 422, {"fields": unknown})

    result: dict[str, Any] = {"aircraft_id": _validate_aircraft_id(payload["aircraft_id"])}
    invalid: dict[str, str] = {}
    for field, (minimum, maximum) in MANUAL_BOUNDS.items():
        value = payload[field]
        if isinstance(value, bool):
            invalid[field] = "must be a finite number"
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            invalid[field] = "must be a finite number"
            continue
        if not math.isfinite(number):
            invalid[field] = "must be a finite number"
        elif number < minimum or number > maximum:
            invalid[field] = f"must be between {minimum:g} and {maximum:g}"
        else:
            result[field] = number
    if invalid:
        raise APIError("invalid_measurements", "One or more measurements are invalid", 422, invalid)
    return result