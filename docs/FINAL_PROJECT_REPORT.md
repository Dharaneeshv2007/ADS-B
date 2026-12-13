# ADS-B Aircraft Anomaly Detection System - Final Technical Report

## Cleanup and restructuring status

- Pre-change project backup stored outside the repository.
- Browser assets moved to `frontend/`.
- Source and derived CSV files moved to `data/`.
- Training and preprocessing scripts/configuration moved to `ml/`.
- Technical documentation moved to `docs/`.
- Project-root-relative path resolution added to the Flask app and training pipeline.
- `.gitignore` added for caches, virtual environments, secrets, local IDE settings, quarantine content, and temporary files.
- Python and pytest cache directories removed from Git tracking and quarantined.
- Phase-one `.bak` files quarantined and retained for approval-based permanent deletion.

## Project overview

The application combines a persisted Isolation Forest model, cached historical ADS-B observations, a Flask API, and a responsive monitoring dashboard. It supports one-observation inference, aircraft history, trajectory charts, a Leaflet map, explainability, monitoring priority, pattern discovery, fingerprints, CSV export, and JSON reports.

## Problem statement

The source data has no independent ground-truth anomaly labels. The project therefore frames its output as unsupervised model flags and statistical review indicators, not proof of unsafe or abnormal aviation operations.

## System architecture

```text
Browser dashboard
    -> Flask API
    -> PredictionService / HistoricalAnalysisService
    -> training-fitted Imputer -> Scaler -> Isolation Forest
    -> cached prepared source DataFrame
```

Static dashboard assets are served by Flask. Historical and live manual paths do not retrain estimators.

## Dataset

- Source: `data/tartanaviation_adsb_19k_clean.csv`
- Source rows: 19,714
- Unique aircraft in dataset summary: 4,946
- Measurements: altitude, ground speed, heading, latitude, longitude, range, bearing, data age, GNSS altitude source
- Timestamp fields: year, month, day, hour, minute, second
- Duplicate aircraft/timestamp records: 1,791 retained
- Structural exclusions: 0

## Feature engineering

Cyclic heading and bearing features use sine/cosine. Consecutive observations for each aircraft provide altitude change, vertical rate, speed change, circular heading change, haversine-derived track speed, and ground-speed discrepancy. Intervals are used only for positive elapsed time within 600 seconds.

## ML methodology and validation

The saved baseline is a scikit-learn Isolation Forest with contamination 0.05. A leakage-aware chronological and aircraft-disjoint split held later unseen aircraft for validation. The stored split has 15,771 training rows and 1,147 validation rows across disjoint aircraft.

No ground-truth labels are available. Independent accuracy, precision, recall, ROC-AUC, or PR-AUC cannot be reported. Validation uses flag rates and score distributions only. Existing prediction CSV labels are not used as targets.

## Prediction workflow

Manual requests pass seven source measurements and aircraft ID. Missing trajectory context is imputed by the training-fitted saved imputer. Historical observations are preprocessed once, scored once, and cached. The saved model, scaler, and imputer are reused for every later request.

## Unique features

- Behavior fingerprint: typical altitude/speed/heading and movement summaries
- Separate overall-training and individual-aircraft deviations
- Five-observation minimum for individual profile comparison
- Local one-feature replacement sensitivity explanation
- Monitoring priority from documented and transparent components
- Repeated flags, event timeline, 0.1-degree geographic buckets, and CSV/JSON exports

## Screenshots and UI verification

Browser verification was performed against `http://127.0.0.1:5000` at desktop and 390-pixel mobile widths. The dashboard rendered the dataset summary and backend connection state. Historical search for aircraft `10801356` rendered 269 observations, 269 timestamped map positions, fingerprint ranges, and a Low monitoring priority. No stored screenshot image is included in the repository; screenshots can be added as release evidence when deployment is available.

## Test results

- `pytest -q`: 17 passed, 3 subtests passed
- Python compile check: passed
- JavaScript syntax check: passed
- Live `/health`: HTTP 200
- Live `/`: HTTP 200
- Browser desktop and mobile rendering: no broken visible layout observed
- Browser historical search: real 269-observation result, map, fingerprint, and priority loaded

## Limitations

- No independent anomaly labels or safety outcomes
- Isolation Forest results are statistical flags, not operational proof
- Missing manual trajectory context is median-imputed
- Monitoring priority is not a validated aviation safety score
- Geographic clustering is a coarse 0.1-degree descriptive pattern
- External map tiles and public fonts/CDN assets require internet access
- Individual fingerprints require at least five observations
- No live ADS-B feed or real-time ingestion is implemented

## Future improvements

- Add independent labeled validation data
- Add streaming ingestion and live state management
- Add persisted audit logs and request tracing
- Add authentication for deployment when data access is restricted
- Evaluate SHAP-compatible or native tree explanations
- Add automated browser tests to CI
- Add formal geographic uncertainty and route-aware baselines
