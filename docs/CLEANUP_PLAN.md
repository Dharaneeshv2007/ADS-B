# ADS-B Project Audit and Cleanup Plan

## Baseline

The repository was clean before restructuring. A pre-change backup was created outside the repository. Baseline verification passed: 26 pytest tests, 3 pytest subtests, JavaScript syntax validation, and Python compilation.

## Original top-level layout

The application, services, tests, datasets, frontend assets, ML scripts, reports, model artifacts, configuration, documentation, caches, and virtual environment were mixed at the repository root.

## Audit classification

- **Essential:** `app.py`, `wsgi.py`, `model.py`, `input_validation.py`, `services/`, `frontend/`, `artifacts/`, `threshold_config.json`, `requirements.txt`, `Dockerfile`, and `tartanaviation_adsb_19k_clean.csv`.
- **Important:** `ml/train_pipeline.py`, `ml/adsb_preprocessing.py`, `ml/feature_config.json`, derived historical/prediction CSV files, reports, and visualizations.
- **Development:** test files and local `.pytest_cache`.
- **Documentation:** `README.md`, API, pipeline, final report, and cleanup plan.
- **Quarantined, not permanently deleted:** phase-one `.bak` files and Python/pytest cache directories.

## Proposed and applied safe restructure

- Move browser assets to `frontend/`.
- Move source and derived CSV files to `data/`.
- Move training and preprocessing scripts/configuration to `ml/`.
- Move project documentation to `docs/`.
- Keep runtime services, model artifacts, reports, tests, and deployment files in clear locations.
- Add project-root and folder-relative path resolution.
- Add `.gitignore` coverage for caches, virtual environments, secrets, quarantine content, local IDE settings, and temporary backups.

## Risk review

The `adsb_predictions.csv`, `adsb_with_predictions.csv`, and `adsb_anomalies_only.csv` files are retained as derived datasets because they are documented and data-quality-audited. The Isolation Forest, imputer, scaler, feature schema, training configuration, metadata, and source CSV are retained. No Git, `.env`, dataset, model, historical record, or tracked IDE file is scheduled for permanent deletion.

## Permanent deletion candidates

No dataset, model artifact, historical record, secret, or application source has been permanently deleted. Python and pytest cache directories were identified as generated files, removed from Git tracking, and quarantined. Approved permanent cleanup removed the quarantine directory and cache content. The three phase-one `.bak` files were also permanently removed because the user approved permanent deletion.
