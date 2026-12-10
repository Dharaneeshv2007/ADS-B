"""Compatibility entry point for the observation-level historical analysis."""

from services.historical_service import HistoricalAnalysisService


def get_aircraft_result(
    aircraft_id: str,
    historical_service: HistoricalAnalysisService,
) -> dict[str, object]:
    """Return historical observation analysis without assigning an aircraft label."""
    return historical_service.analyze(aircraft_id)