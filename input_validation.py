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


MANUAL_FEATURES = (
    "altitude_ft",
    "ground_speed_kts",
    "heading_deg",
    "latitude",
    "longitude",
    "range_nm",
    "bearing_deg",
)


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
    allowed = {"aircraft_id", *MANUAL_FEATURES}
    missing = sorted(
        field for field in MANUAL_FEATURES
        if field not in payload or payload[field] is None
    )
    unknown = sorted(payload.keys() - allowed)
    if "aircraft_id" not in payload:
        raise APIError("missing_fields", "Aircraft identifier is required", 400, {"fields": ["aircraft_id"]})
    if unknown:
        raise APIError("unknown_fields", "Unexpected fields are not accepted", 422, {"fields": unknown})

    result: dict[str, Any] = {
        "aircraft_id": _validate_aircraft_id(payload["aircraft_id"]),
        "_missing_fields": missing,
    }
    invalid: dict[str, str] = {}
    for field in MANUAL_FEATURES:
        if field in missing:
            continue
        value = payload[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            invalid[field] = "must be a finite number"
            continue
        try:
            number = float(value)
        except OverflowError:
            invalid[field] = "must be a finite number"
            continue
        if not math.isfinite(number):
            invalid[field] = "must be a finite number"
        else:
            result[field] = number
    if invalid:
        raise APIError("invalid_measurements", "One or more measurements are invalid", 422, invalid)
    return result