"""Flask API for persisted ADS-B anomaly predictions and historical analysis."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS

from input_validation import APIError, validate_manual_payload
from model import get_aircraft_result
from services.explanation_service import ExplanationService
from services.historical_service import AircraftNotFoundError, HistoricalAnalysisService
from services.hybrid_detection import HybridDetectionService
from services.model_loader import ModelLoadingService
from services.prediction_service import PredictionService


ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontend"
DATA_DIR = ROOT / "data"
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("adsb.api")


def _success(data: dict[str, Any], status_code: int = 200):
    return jsonify({"status": "success", "data": data}), status_code


def create_app(
    config: dict[str, Any] | None = None,
    model_service: ModelLoadingService | None = None,
    history_service: HistoricalAnalysisService | None = None,
) -> Flask:
    app = Flask(__name__)
    production = os.environ.get("FLASK_ENV", "development").lower() == "production"
    app.config.update(
        ARTIFACT_DIR=ROOT / "artifacts",
        HISTORICAL_DATASET=DATA_DIR / "tartanaviation_adsb_19k_clean.csv",
        THRESHOLD_CONFIG=ROOT / "threshold_config.json",
        CORS_ORIGINS=os.environ.get("CORS_ORIGINS", "" if production else "*"),
        ENVIRONMENT=os.environ.get("FLASK_ENV", "development"),
        MAX_CONTENT_LENGTH=int(os.environ.get("MAX_REQUEST_BYTES", "16384")),
    )
    if config:
        app.config.update(config)

    origins = app.config["CORS_ORIGINS"]
    if isinstance(origins, str) and origins != "*":
        origins = [origin.strip() for origin in origins.split(",") if origin.strip()]
    if origins:
        CORS(app, resources={r"/api/*": {"origins": origins}, r"/health": {"origins": origins}})

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        return response

    loaded_model = model_service or ModelLoadingService(Path(app.config["ARTIFACT_DIR"]))
    explanation_service = ExplanationService(loaded_model)
    hybrid_service = HybridDetectionService(Path(app.config["THRESHOLD_CONFIG"]))
    prediction_service = PredictionService(
        loaded_model, explanation_service, hybrid_service
    )
    historical = history_service or HistoricalAnalysisService(
        Path(app.config["HISTORICAL_DATASET"]), loaded_model, hybrid_service
    )
    app.extensions["adsb_model_service"] = loaded_model
    app.extensions["adsb_prediction_service"] = prediction_service
    app.extensions["adsb_hybrid_service"] = hybrid_service
    app.extensions["adsb_history_service"] = historical

    @app.get("/health")
    def health():
        return _success(
            {
                "status": "ready",
                "model_loaded": True,
                "historical_dataset_loaded": historical.is_ready(),
            }
        )

    @app.get("/")
    def dashboard():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.get("/style.css")
    def dashboard_styles():
        return send_from_directory(FRONTEND_DIR, "style.css")

    @app.get("/script.js")
    def dashboard_script():
        return send_from_directory(FRONTEND_DIR, "script.js")

    @app.post("/api/predict/manual")
    @app.post("/api/predictions/manual")
    @app.post("/predict")
    def predict_manual():
        payload = request.get_json(silent=True)
        validated = validate_manual_payload(payload)
        logger.info("Manual prediction requested aircraft_id=%s", validated["aircraft_id"])
        result = prediction_service.predict_manual(validated)
        return _success(result)

    @app.get("/api/aircraft/<aircraft_id>/history")
    def aircraft_history(aircraft_id: str):
        return _success(historical.history(aircraft_id))

    @app.get("/api/aircraft/<aircraft_id>/analysis")
    def aircraft_analysis(aircraft_id: str):
        return _success(get_aircraft_result(aircraft_id, historical))

    @app.get("/api/aircraft/<aircraft_id>/report")
    def aircraft_report(aircraft_id: str):
        analysis = get_aircraft_result(aircraft_id, historical)
        history = historical.history(aircraft_id)
        return _success({"report_type": "aircraft_behavior_analysis", "aircraft": history["aircraft_id"], "observation_count": history["observation_count"], "analysis": analysis, "limitations": ["Unsupervised model output, not ground truth", "No validated aviation safety determination", "Individual profile is used only when at least five observations exist"]})

    @app.get("/api/aircraft/<aircraft_id>/export.csv")
    def aircraft_csv_export(aircraft_id: str):
        csv_text = historical.export_aircraft_csv(aircraft_id)
        safe_id = "".join(character for character in aircraft_id if character.isalnum() or character in "-_") or "aircraft"
        return Response(csv_text, mimetype="text/csv", headers={"Content-Disposition": f'attachment; filename="{safe_id}_analysis.csv"'})

    @app.get("/api/patterns")
    def anomaly_patterns():
        return _success(historical.pattern_discovery())

    @app.get("/api/model")
    def model_information():
        information = loaded_model.model_information()
        information["physical_thresholds"] = hybrid_service.configuration_summary()
        information["dashboard_summary"] = historical.dashboard_summary()
        return _success(information)

    @app.errorhandler(APIError)
    def handle_api_error(error: APIError):
        return (
            jsonify(
                {
                    "status": "error",
                    "error": {
                        "code": error.code,
                        "message": error.message,
                        "details": error.details,
                    },
                }
            ),
            error.status_code,
        )

    @app.errorhandler(AircraftNotFoundError)
    def handle_aircraft_not_found(error: AircraftNotFoundError):
        return (
            jsonify(
                {
                    "status": "error",
                    "error": {
                        "code": "aircraft_not_found",
                        "message": "No usable historical observations were found for this aircraft_id",
                        "details": {"aircraft_id": str(error)},
                    },
                }
            ),
            404,
        )

    @app.errorhandler(404)
    def handle_not_found(error: Exception):
        logger.debug("Handled unknown endpoint: %s", error)
        return jsonify(
            {
                "status": "error",
                "error": {"code": "not_found", "message": "Endpoint not found", "details": {}},
            }
        ), 404

    @app.errorhandler(405)
    def handle_method_not_allowed(error: Exception):
        logger.debug("Handled unsupported HTTP method: %s", error)
        return jsonify(
            {
                "status": "error",
                "error": {
                    "code": "method_not_allowed",
                    "message": "HTTP method is not allowed for this endpoint",
                    "details": {},
                },
            }
        ), 405

    @app.errorhandler(Exception)
    def handle_unexpected_error(error: Exception):
        logger.exception("Unhandled API error", exc_info=error)
        return jsonify(
            {
                "status": "error",
                "error": {
                    "code": "internal_server_error",
                    "message": "An unexpected server error occurred",
                    "details": {},
                },
            }
        ), 500

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
        use_reloader=False,
    )