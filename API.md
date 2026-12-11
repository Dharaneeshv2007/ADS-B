# ADS-B Prediction API

The Flask backend loads the Phase 1 joblib artifacts once when the application starts. Requests never retrain a model. Successful responses use `{"status":"success","data":...}`; errors use `{"status":"error","error":{"code":"...","message":"...","details":{...}}}`.

## Start

Development:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Production WSGI:

```powershell
set FLASK_ENV=production
set FLASK_DEBUG=0
set CORS_ORIGINS=http://127.0.0.1:5000
waitress-serve --host=0.0.0.0 --port=5000 wsgi:application
```

The default address is `http://127.0.0.1:5000`. Configure `HOST`, `PORT`, `LOG_LEVEL`, comma-separated `CORS_ORIGINS`, and `MAX_REQUEST_BYTES`. CORS defaults to `*` only for development; production is same-origin or explicitly configured by `CORS_ORIGINS`. Keep `FLASK_DEBUG=0` in production.

## Manual prediction

`POST /api/predict/manual` (also available at `/api/predictions/manual` and legacy `/predict`) accepts all seven measurements and an identifier. `aircraft_id` is validated and returned, but is never passed to the estimator.

```json
{
  "aircraft_id": "12613781",
  "altitude_ft": 12000,
  "ground_speed_kts": 220,
  "heading_deg": 359,
  "latitude": 40.5,
  "longitude": -80.0,
  "range_nm": 12,
  "bearing_deg": 179
}
```

Example:

```powershell
curl.exe -X POST http://127.0.0.1:5000/api/predict/manual `
  -H "Content-Type: application/json" `
  -d '{"aircraft_id":"12613781","altitude_ft":12000,"ground_speed_kts":220,"heading_deg":359,"latitude":40.5,"longitude":-80.0,"range_nm":12,"bearing_deg":179}'
```

The response contains the one-observation label, both score conventions, local feature sensitivity results, and separate data-quality context. `decision_score` is scikit-learn's Isolation Forest `decision_function`: higher means more normal, and negative values are flagged. `anomaly_score` is its negative: higher means more anomalous. The label is computed by the saved model's `predict` method.

Heading and bearing are transformed to sine/cosine values in the saved feature order. The model also requires context and trajectory features that manual requests cannot provide. Those unavailable inputs are `NaN` and filled by the saved, training-fitted median imputer before the saved scaler and model are applied. This behavior is explicit, but manual predictions do not contain the full context available to historical scoring.

Input limits are altitude -2,000 to 60,000 ft, ground speed 0 to 1,000 kt, heading 0 to 360 degrees, valid latitude/longitude ranges, range 0 to 10,000 nm, and bearing -180 to 180 degrees. Missing fields return 400; malformed or out-of-range values return 422.

## Historical analysis

- `GET /api/aircraft/{aircraft_id}/history` returns each usable observation, its prediction, scores, timestamp, feature values, and data-quality flags.
- `GET /api/aircraft/{aircraft_id}/analysis` returns normal and anomalous observations separately, anomalous timestamps, anomaly frequency, the highest anomaly-score observations, and a descriptive historical assessment.

An observation flagged by the model is not a classification of the aircraft. The historical assessment deliberately reports frequency and leaves `aircraft_level_classification` null. “Most suspicious” is ordered by anomaly score, independently of whether that row crosses the model's anomaly threshold.

Historical source observations are preprocessed and scored once at startup, then cached for API reads. Structurally unusable rows are excluded using the same preparation rules as training and reported in `artifacts/training_metadata.json`; the current source audit found zero such rows. Duplicate timestamp observations are preserved. The historical engine uses the trajectory-gap setting stored in training metadata.

## Other endpoints

- `GET /api/model`: algorithm, ordered feature schema, training dataset version, saved configuration, score semantics, and an additive `dashboard_summary` computed from cached saved-model predictions. Summary counts are unsupervised model outputs, not ground-truth statistics; “recent” means latest timestamps in the historical dataset, not live traffic.
- `GET /health`: model and historical dataset readiness.

The dashboard is served at `/` with its local CSS and JavaScript assets. This does not add or replace an API endpoint. Chart.js, Leaflet, web fonts, and OpenStreetMap tiles are loaded from their public CDNs, so internet access is required for those assets; the observation table and API features continue to work if a visualization library cannot load.

All errors share the structured response shape. Unknown aircraft IDs return 404. The explanation is a one-feature-at-a-time reference perturbation through the actual saved model, compared with training medians. It is a local score sensitivity, not a causal explanation; correlated features interact and effects are not additive. Data-quality flags, model statistical anomalies, and potential operational flight behavior are kept distinct. This project has no independent ground-truth labels, so predictions must not be presented as validated aviation safety determinations.

## Phase 4 advanced analysis

- `GET /api/aircraft/{aircraft_id}/analysis` now includes consecutive-observation behavior analysis, model explanations for anomalous records, a behavior fingerprint, monitoring priority, and an anomaly event timeline.
- `GET /api/patterns` returns descriptive dataset patterns: repeated anomalous aircraft, hour-of-day counts, top movement summaries, and 0.1-degree latitude/longitude clusters containing at least two anomalous observations.
- `GET /api/aircraft/{aircraft_id}/report` returns the downloadable JSON analysis document.
- `GET /api/aircraft/{aircraft_id}/export.csv` returns timestamped aircraft observations and model labels as a CSV attachment.

Behavior fingerprints use actual historical observations only. Ranges are 25th-75th percentile bands, heading variation is a linear summary of observed headings, and trajectory changes are derived from adjacent observations with positive intervals no longer than 600 seconds. A fingerprint for an individual aircraft is reported only with at least five observations. Latest observations are compared separately with the overall training distribution and, when sufficient history exists, with that aircraft's median/MAD profile.

The monitoring priority index is a deterministic 0-100 review indicator: up to 40 points for the maximum model anomaly score, 30 for repeated anomaly frequency, 20 for unusual movement magnitude, and 10 for source reliability. It uses Low (0-34.9), Elevated (35-69.9), and High (70-100) labels. It is not a validated aviation safety risk score and must not be described as evidence of danger.

Geographic clusters are 0.1-degree grid buckets with a minimum of two model-anomalous observations. Cluster co-location is not proof of an incident, route anomaly, or shared cause. Pattern combinations and feature frequencies remain descriptive model output because independent aviation labels are unavailable.

## Tests

Run the API test suite with:

```powershell
python -m unittest discover -s tests -v
```