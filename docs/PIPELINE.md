# ADS-B Anomaly Detection Pipeline

This pipeline adds a reproducible training path alongside the existing app and scripts. It does not modify or overwrite any input CSV. Model-generated labels in existing prediction files are never treated as ground truth.

## Install and run

```powershell
python -m pip install -r requirements.txt
python ml/train_pipeline.py
```

Optional paths can be supplied with `--input`, `--output-dir`, `--report-dir`, `--plot-dir`, and `--config`. Relative paths are resolved from the project directory.

## Outputs

- `reports/data_quality/data_quality_report.md` and `.json`: audit of every CSV in `data/`, including missingness, exact duplicates, timestamp/key collisions, numeric summaries, IQR outlier counts, zero/negative values, invalid ranges, and prediction-label caveats.
- `reports/model_evaluation_report.md`, `model_comparison.csv`, and `.json`: feature-set and algorithm comparisons using an aircraft-disjoint chronological holdout. These are unsupervised diagnostics, not accuracy metrics.
- `visualizations/validation_flag_rates.png` and `baseline_score_distribution.png`.
- `artifacts/isolation_forest.joblib`, `imputer.joblib`, `scaler.joblib`, `feature_schema.joblib`, `training_config.joblib`, and `training_metadata.json`.
- `artifacts/scored_observations.csv`: engineered observations, split assignment, anomaly score, and model-generated prediction. These labels are not validated ground truth.

## Phase 4 advanced analysis

The historical service derives consecutive behavior features from timestamps and each aircraft's prior observation. It treats intervals above 600 seconds or nonpositive intervals as unavailable. Altitude, speed, circular heading, and haversine-derived track movement are summarized separately. Geographic anomaly clusters use 0.1-degree latitude/longitude buckets and require at least two anomalous observations.

Aircraft fingerprints compare the latest observation against two independent baselines: the overall prepared training-data distribution and, only at five or more observations, that aircraft's own median/MAD profile. Missing history is never invented. Robust Z values use median absolute deviation and training percentiles use the empirical fraction of observations below or equal to the latest value.

Anomaly explanations are one-feature-at-a-time perturbations through the saved Isolation Forest: each actual value is replaced with the training-fitted median and the anomaly score is recomputed. This is model sensitivity rather than SHAP or causal attribution. Aviation interpretations are generated only as review prompts and are not treated as explanations of operational cause.

Monitoring priority combines four transparent components: maximum anomaly score, repeated anomaly frequency, movement magnitude, and data-quality reliability. Thresholds are 35 and 70. The result is explicitly scoped as a review indicator. These outputs have no validated ground truth, and their use does not establish danger, airworthiness, intent, or regulatory status.

## Hybrid prediction

The API reuses the saved Isolation Forest, training-fitted median imputer, scaler, and saved feature order. Manual inputs do not include prior-observation trajectory features, so the response reports the resulting feature coverage and the model's separate statistical decision. The physical checks are configured in `threshold_config.json`: geographic coordinate domains and non-negative speed/distance magnitudes are critical constraints; heading and bearing bounds are encoding warnings. Altitude, vertical rate, and upper speed are intentionally unbounded because this dataset does not identify aircraft type and operating context sufficiently to justify universal performance limits. A critical threshold violation or a statistical model flag yields `ANOMALY`; otherwise the hybrid result is `NORMAL`, with `UNKNOWN` for incomplete manual measurements or unavailable model evaluation.

## Method and limitations

Timestamp fields are assembled from the source date/time columns. Exact duplicate rows are reported but not removed. Distinct records with the same aircraft and timestamp are also retained and reported; their interval-derived features are unavailable for that zero-duration interval. During model fitting, structural failures and measurements outside basic coordinate/speed/heading/range/bearing domains are excluded and counted. Historical scoring retains finite, identifiable records with physical-domain violations so the threshold validator can report them. Negative altitude, zero ground speed, and zero heading are retained because they can be physically meaningful or encoding ambiguities; they require source/domain confirmation. Negative `data_age_sec` is converted to missing for imputation.

Heading and bearing are represented with sine/cosine values. Trajectory features use only the immediately prior observation for the same aircraft, after timestamp sorting; nonpositive intervals and gaps above 600 seconds are masked. The strict validation split trains on observations at or before the 80th-percentile timestamp and validates only later aircraft absent from training. Later rows belonging to aircraft seen in training are excluded from validation, reducing sample size but avoiding aircraft leakage.

Median imputation and `StandardScaler` are fitted on training observations only. Position-only and relative-position-only ablations compare latitude/longitude with range/bearing representations because those may encode overlapping geography. Isolation Forest is the explicit saved baseline. Local Outlier Factor (`novelty=True`) and One-Class SVM are comparison candidates. Contamination/nu grids affect predicted flag rates, so no candidate is automatically selected from flag rate, score distribution, or overlap. Independent labels are absent, so precision, recall, F1, confusion matrix, ROC-AUC, and PR-AUC are not reported. Operational review and labeled evaluation are still required before interpreting alerts as real-world anomalies.

Dataset version is the SHA-256 digest of the input file. Re-running with the same input, config, and dependency versions records the data and setup needed to reproduce the pipeline; some estimator-level numerical variation can still depend on library/platform versions.