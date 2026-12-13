"""Reproducible, group-disjoint ADS-B anomaly detection training pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

try:
    from ml.adsb_preprocessing import prepare_source_data, write_data_quality_reports
except ModuleNotFoundError:
    from adsb_preprocessing import prepare_source_data, write_data_quality_reports


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "tartanaviation_adsb_19k_clean.csv"
DEFAULT_CONFIG = ML_DIR / "feature_config.json"


def _resolve_path(value: str | Path, root: Path = PROJECT_ROOT) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _make_model(
    algorithm: str,
    parameter: float,
    config: dict[str, Any],
    training_rows: int,
    random_seed: int,
) -> Any:
    if algorithm == "IsolationForest":
        return IsolationForest(
            n_estimators=int(config["isolation_forest_estimators"]),
            contamination=parameter,
            random_state=random_seed,
            n_jobs=-1,
        )
    if algorithm == "LocalOutlierFactor":
        return LocalOutlierFactor(
            n_neighbors=min(int(config["lof_neighbors"]), training_rows - 1),
            contamination=parameter,
            novelty=True,
            n_jobs=-1,
        )
    if algorithm == "OneClassSVM":
        return OneClassSVM(kernel="rbf", gamma="scale", nu=parameter)
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def _score_candidate(
    algorithm: str,
    model: Any,
    validation_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    prediction = model.predict(validation_matrix)
    anomaly_score = -model.decision_function(validation_matrix)
    if not np.isfinite(anomaly_score).all():
        raise ValueError(f"{algorithm} returned non-finite validation scores")
    return prediction, anomaly_score


def _run_evaluation(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    model_config: dict[str, Any],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    records: list[dict[str, Any]] = []
    baseline_validation_scores: np.ndarray | None = None
    baseline_mask: np.ndarray | None = None
    evaluation_cache: dict[tuple[str, str, float], tuple[np.ndarray, np.ndarray]] = {}
    saved_components: dict[str, Any] | None = None

    grids = [
        ("IsolationForest", model_config["isolation_forest_contamination_grid"]),
        ("LocalOutlierFactor", model_config["lof_contamination_grid"]),
        ("OneClassSVM", model_config["one_class_svm_nu_grid"]),
    ]
    saved_config = model_config["saved_baseline"]

    for feature_set_name, features in feature_sets.items():
        train_values = training[features].replace([np.inf, -np.inf], np.nan)
        validation_values = validation[features].replace([np.inf, -np.inf], np.nan)
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        training_imputed = imputer.fit_transform(train_values)
        validation_imputed = imputer.transform(validation_values)
        scaler = StandardScaler()
        training_scaled = scaler.fit_transform(training_imputed)
        validation_scaled = scaler.transform(validation_imputed)

        for algorithm, parameters in grids:
            for parameter in parameters:
                parameter = float(parameter)
                model = _make_model(
                    algorithm, parameter, model_config, len(training_scaled), seed
                )
                model.fit(training_scaled)
                prediction, anomaly_score = _score_candidate(
                    algorithm, model, validation_scaled
                )
                key = (feature_set_name, algorithm, parameter)
                evaluation_cache[key] = (prediction, anomaly_score)
                records.append(
                    {
                        "feature_set": feature_set_name,
                        "algorithm": algorithm,
                        "parameter_name": "nu" if algorithm == "OneClassSVM" else "contamination",
                        "parameter_value": parameter,
                        "training_rows": int(len(training)),
                        "validation_rows": int(len(validation)),
                        "validation_anomalies": int((prediction == -1).sum()),
                        "validation_anomaly_rate": float((prediction == -1).mean()),
                        "validation_anomaly_score_mean": float(anomaly_score.mean()),
                        "validation_anomaly_score_median": float(np.median(anomaly_score)),
                        "validation_anomaly_score_q01": float(np.quantile(anomaly_score, 0.01)),
                        "validation_anomaly_score_q99": float(np.quantile(anomaly_score, 0.99)),
                        "ground_truth_metrics_available": False,
                    }
                )
                if (
                    feature_set_name == saved_config["feature_set"]
                    and algorithm == saved_config["algorithm"]
                    and parameter == float(saved_config["contamination"])
                ):
                    saved_components = {
                        "model": model,
                        "imputer": imputer,
                        "scaler": scaler,
                        "features": features.copy(),
                    }

    baseline_key = (
        saved_config["feature_set"],
        saved_config["algorithm"],
        float(saved_config["contamination"]),
    )
    if baseline_key not in evaluation_cache or saved_components is None:
        raise ValueError("Configured saved baseline is missing from the evaluation grid")
    baseline_prediction, baseline_validation_scores = evaluation_cache[baseline_key]
    baseline_mask = baseline_prediction == -1
    baseline_count = max(1, int(np.ceil(0.05 * len(validation))))
    baseline_top = set(np.argsort(baseline_validation_scores)[-baseline_count:].tolist())

    for record in records:
        key = (record["feature_set"], record["algorithm"], record["parameter_value"])
        _, scores = evaluation_cache[key]
        candidate_top = set(np.argsort(scores)[-baseline_count:].tolist())
        union = baseline_top | candidate_top
        record["top_5pct_jaccard_vs_saved_baseline"] = (
            len(baseline_top & candidate_top) / len(union) if union else 1.0
        )

    predictions = pd.DataFrame(
        {
            "validation_anomaly_score": baseline_validation_scores,
            "validation_prediction": np.where(baseline_mask, -1, 1),
        },
        index=validation.index,
    )
    return pd.DataFrame(records), {**saved_components, "validation": predictions}


def _plot_evaluation(
    evaluation: pd.DataFrame,
    baseline_validation_scores: np.ndarray,
    plot_dir: Path,
) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    summary = evaluation.copy()
    summary["configuration"] = (
        summary["feature_set"] + " / " + summary["algorithm"] + " / "
        + summary["parameter_name"] + "=" + summary["parameter_value"].astype(str)
    )
    figure_height = max(7.0, len(summary) * 0.27)
    figure, axis = plt.subplots(figsize=(12, figure_height))
    colors = [
        "#c05b3f" if algorithm == "IsolationForest" else "#327a78" if algorithm == "LocalOutlierFactor" else "#526c9b"
        for algorithm in summary["algorithm"]
    ]
    axis.barh(summary["configuration"], summary["validation_anomaly_rate"], color=colors)
    axis.set_xlabel("Validation observations flagged (fraction)")
    axis.set_title("Unsupervised validation flag rates (not accuracy metrics)")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(plot_dir / "validation_flag_rates.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(baseline_validation_scores, bins=40, color="#327a78", edgecolor="white")
    axis.set_xlabel("Isolation Forest anomaly score (higher is more unusual)")
    axis.set_ylabel("Validation observations")
    axis.set_title("Saved baseline validation score distribution")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(plot_dir / "baseline_score_distribution.png", dpi=150)
    plt.close(figure)


def _write_evaluation_report(
    evaluation: pd.DataFrame,
    metadata: dict[str, Any],
    report_dir: Path,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    evaluation.to_csv(report_dir / "model_comparison.csv", index=False)
    evaluation.to_json(
        report_dir / "model_comparison.json", orient="records", indent=2
    )
    lines = [
        "# ADS-B Unsupervised Model Evaluation",
        "",
        "No independent ground-truth anomaly labels were present. Precision, recall, F1, confusion matrix, ROC-AUC, and PR-AUC are therefore not calculated.",
        "The existing prediction CSVs contain prior model outputs and are not used as labels or training targets.",
        "Validation is later in time than training and has no aircraft IDs in common with training. The resulting validation subset is limited to aircraft first observed after the cutoff.",
        "Flag rates, score distributions, and top-5% Jaccard overlap are unsupervised diagnostics, not estimates of accuracy or operational value.",
        "No algorithm was auto-selected from these diagnostics. The saved model is the explicitly configured Isolation Forest baseline.",
        "",
        "## Split",
        "",
        f"- Cutoff: `{metadata['split']['cutoff_timestamp']}`",
        f"- Training: {metadata['split']['training_rows']} rows, {metadata['split']['training_aircraft']} aircraft",
        f"- Validation: {metadata['split']['validation_rows']} rows, {metadata['split']['validation_aircraft']} disjoint aircraft",
        f"- Excluded from split evaluation: {metadata['split']['excluded_rows']}",
        "",
        "## Model Comparison",
        "",
        "| Features | Algorithm | Parameter | Validation flag rate | Mean anomaly score | Top-5% Jaccard vs saved baseline |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for record in evaluation.to_dict(orient="records"):
        parameter = f"{record['parameter_name']}={record['parameter_value']}"
        lines.append(
            f"| {record['feature_set']} | {record['algorithm']} | {parameter} | "
            f"{record['validation_anomaly_rate']:.4f} | "
            f"{record['validation_anomaly_score_mean']:.5f} | "
            f"{record['top_5pct_jaccard_vs_saved_baseline']:.4f} |"
        )
    (report_dir / "model_evaluation_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run_pipeline(
    dataset_path: Path,
    output_dir: Path,
    report_dir: Path,
    plot_dir: Path,
    config_path: Path,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    feature_sets = config["feature_sets"]
    validation_config = config["validation"]
    model_config = config["models"]
    if float(validation_config["chronological_training_quantile"]) <= 0.5:
        raise ValueError("chronological_training_quantile must be greater than 0.5")

    quality_report = write_data_quality_reports(
        PROJECT_ROOT / "data",
        report_dir / "data_quality",
    )
    raw = pd.read_csv(dataset_path, low_memory=False)
    prepared, preprocessing_counts = prepare_source_data(
        raw,
        max_trajectory_gap_seconds=float(validation_config["max_trajectory_gap_seconds"]),
    )
    for feature_set, features in feature_sets.items():
        missing_features = [name for name in features if name not in prepared]
        if missing_features:
            raise ValueError(f"Feature set {feature_set} references missing columns: {missing_features}")

    cutoff = prepared["timestamp"].quantile(
        float(validation_config["chronological_training_quantile"])
    )
    training_mask = prepared["timestamp"].le(cutoff)
    training_aircraft = set(prepared.loc[training_mask, "aircraft_id"].tolist())
    later_mask = prepared["timestamp"].gt(cutoff)
    validation_mask = later_mask & ~prepared["aircraft_id"].isin(training_aircraft)
    split_mask = training_mask | validation_mask
    training = prepared.loc[training_mask].copy()
    validation = prepared.loc[validation_mask].copy()
    if training.empty or validation.empty:
        raise ValueError("Chronological aircraft-disjoint split produced an empty partition")
    if set(training["aircraft_id"]) & set(validation["aircraft_id"]):
        raise AssertionError("Aircraft group leakage detected between training and validation")
    if training["timestamp"].max() > validation["timestamp"].min():
        raise AssertionError("Chronological ordering violated by the validation split")

    seed = int(validation_config["random_seed"])
    evaluation, saved = _run_evaluation(
        training, validation, feature_sets, model_config, seed
    )
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_file": dataset_path.name,
        "dataset_sha256": _sha256(dataset_path),
        "dataset_version": _sha256(dataset_path)[:16],
        "source_rows": int(len(raw)),
        "preprocessing_counts": preprocessing_counts,
        "split": {
            "strategy": validation_config["strategy"],
            "chronological_training_quantile": float(validation_config["chronological_training_quantile"]),
            "cutoff_timestamp": str(cutoff),
            "training_rows": int(len(training)),
            "training_aircraft": int(training["aircraft_id"].nunique()),
            "validation_rows": int(len(validation)),
            "validation_aircraft": int(validation["aircraft_id"].nunique()),
            "aircraft_overlap": 0,
            "excluded_rows": int((~split_mask).sum()),
            "excluded_later_rows_from_training_aircraft": int(
                (later_mask & prepared["aircraft_id"].isin(training_aircraft)).sum()
            ),
        },
        "features": {
            "feature_sets": feature_sets,
            "saved_baseline": model_config["saved_baseline"],
            "trajectory_gap_seconds": float(validation_config["max_trajectory_gap_seconds"]),
        },
        "ground_truth_labels_available": False,
        "ground_truth_metrics_calculated": False,
        "dependencies": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "quality_audit_files": [item["file"] for item in quality_report["datasets"]],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = {
        "algorithm": model_config["saved_baseline"]["algorithm"],
        "feature_set": model_config["saved_baseline"]["feature_set"],
        "contamination": float(model_config["saved_baseline"]["contamination"]),
        "random_seed": seed,
    }
    joblib.dump(saved["model"], output_dir / "isolation_forest.joblib")
    joblib.dump(saved["imputer"], output_dir / "imputer.joblib")
    joblib.dump(saved["scaler"], output_dir / "scaler.joblib")
    joblib.dump(
        {"feature_set": baseline["feature_set"], "features": saved["features"]},
        output_dir / "feature_schema.joblib",
    )
    joblib.dump(baseline, output_dir / "training_config.joblib")
    (output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output_dir / "feature_config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False), encoding="utf-8"
    )

    scores = saved["model"].decision_function(
        saved["scaler"].transform(
            saved["imputer"].transform(prepared[saved["features"]].replace([np.inf, -np.inf], np.nan))
        )
    )
    predictions = saved["model"].predict(
        saved["scaler"].transform(
            saved["imputer"].transform(prepared[saved["features"]].replace([np.inf, -np.inf], np.nan))
        )
    )
    prepared["dataset_split"] = np.select(
        [training_mask, validation_mask], ["train", "validation"], default="excluded"
    )
    prepared["anomaly_score"] = -scores
    prepared["prediction"] = predictions
    prepared["anomaly_label"] = np.where(predictions == -1, "Anomaly", "Normal")
    prepared.to_csv(output_dir / "scored_observations.csv", index=False)

    report_dir.mkdir(parents=True, exist_ok=True)
    evaluation.to_csv(report_dir / "model_comparison.csv", index=False)
    _write_evaluation_report(evaluation, metadata, report_dir)
    baseline_validation_scores = saved["validation"]["validation_anomaly_score"].to_numpy()
    _plot_evaluation(evaluation, baseline_validation_scores, plot_dir)
    print(f"Dataset version: {metadata['dataset_version']}")
    print(f"Training/validation: {len(training)}/{len(validation)} rows; aircraft overlap: 0")
    print(f"Artifacts: {output_dir}")
    print(f"Reports: {report_dir}")
    print(f"Visualizations: {plot_dir}")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_DATASET, help="Source ADS-B CSV")
    parser.add_argument("--output-dir", default="artifacts", help="Model artifacts and scored rows")
    parser.add_argument("--report-dir", default="reports", help="Quality and evaluation reports")
    parser.add_argument("--plot-dir", default="visualizations", help="Training evaluation plots")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Feature/model JSON config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(
        dataset_path=_resolve_path(args.input),
        output_dir=_resolve_path(args.output_dir),
        report_dir=_resolve_path(args.report_dir),
        plot_dir=_resolve_path(args.plot_dir),
        config_path=_resolve_path(args.config),
    )


if __name__ == "__main__":
    main()