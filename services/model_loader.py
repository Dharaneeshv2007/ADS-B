"""Load persisted training artifacts once and expose ordered inference helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


class ModelArtifactError(RuntimeError):
    """Raised when saved model artifacts are missing or inconsistent."""


class ModelLoadingService:
    def __init__(self, artifact_dir: Path):
        self.artifact_dir = Path(artifact_dir)
        required = {
            "model": self.artifact_dir / "isolation_forest.joblib",
            "imputer": self.artifact_dir / "imputer.joblib",
            "scaler": self.artifact_dir / "scaler.joblib",
            "schema": self.artifact_dir / "feature_schema.joblib",
            "training_config": self.artifact_dir / "training_config.joblib",
            "metadata": self.artifact_dir / "training_metadata.json",
        }
        missing = [str(path) for path in required.values() if not path.is_file()]
        if missing:
            raise ModelArtifactError(f"Required model artifacts are missing: {missing}")

        self.model = joblib.load(required["model"])
        self.imputer = joblib.load(required["imputer"])
        self.scaler = joblib.load(required["scaler"])
        self.schema: dict[str, Any] = joblib.load(required["schema"])
        self.training_config: dict[str, Any] = joblib.load(required["training_config"])
        self.metadata: dict[str, Any] = json.loads(
            required["metadata"].read_text(encoding="utf-8")
        )
        self.feature_names = list(self.schema.get("features", []))
        if not self.feature_names:
            raise ModelArtifactError("Feature schema contains no ordered feature names")
        expected = len(self.feature_names)
        for component_name, component in (
            ("imputer", self.imputer),
            ("scaler", self.scaler),
            ("model", self.model),
        ):
            if getattr(component, "n_features_in_", expected) != expected:
                raise ModelArtifactError(
                    f"{component_name} feature count does not match the saved schema"
                )

    def prepare_matrix(self, features: pd.DataFrame) -> np.ndarray:
        """Apply training-fitted imputation/scaling in the saved feature order."""
        missing = [name for name in self.feature_names if name not in features.columns]
        if missing:
            raise ValueError(f"Inference row is missing schema features: {missing}")
        ordered = features.loc[:, self.feature_names].apply(pd.to_numeric, errors="coerce")
        ordered = ordered.replace([np.inf, -np.inf], np.nan)
        imputed = self.imputer.transform(ordered)
        return self.scaler.transform(imputed)

    def score_features(self, features: pd.DataFrame) -> dict[str, np.ndarray]:
        matrix = self.prepare_matrix(features)
        predictions = self.model.predict(matrix).astype(int)
        decision_scores = self.model.decision_function(matrix).astype(float)
        return {
            "predictions": predictions,
            "decision_scores": decision_scores,
            "anomaly_scores": -decision_scores,
        }

    def model_information(self) -> dict[str, Any]:
        return {
            "algorithm": type(self.model).__name__,
            "feature_set": self.schema.get("feature_set"),
            "feature_order": self.feature_names,
            "training_config": self.training_config,
            "dataset": {
                "file": self.metadata.get("dataset_file"),
                "version": self.metadata.get("dataset_version"),
                "sha256": self.metadata.get("dataset_sha256"),
            },
            "trained_at_utc": self.metadata.get("created_utc"),
            "ground_truth_labels_available": self.metadata.get(
                "ground_truth_labels_available", False
            ),
            "score_semantics": {
                "decision_score": "scikit-learn decision_function; higher is more normal; negative values are classified as anomalies",
                "anomaly_score": "negative decision_score; higher is more anomalous",
            },
            "manual_mode_missing_context": (
                "The manual API accepts the seven source measurements only. Features not supplied by that payload are median-imputed using the saved training-fitted imputer."
            ),
        }