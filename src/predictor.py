"""Safe model loading, strict input validation, and CKD prediction service."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from config import (
    DATASET_SUMMARY_PATH,
    DISCLAIMER_TEXT,
    FEATURE_METADATA,
    METRICS_PATH,
    MODEL_PATH,
    PROBABILITY_DISCLAIMER_TEXT,
    SELECTED_FEATURES_PATH,
)


class ValidationError(Exception):
    """Raised when user prediction inputs fail validation."""

    def __init__(self, errors: dict[str, str], message: str = "Invalid input values provided."):
        super().__init__(message)
        self.errors = errors
        self.message = message


class ModelNotReadyError(Exception):
    """Raised when trained model or metadata artifacts are missing or unreadable."""


_MODEL_CACHE: dict[str, Any] = {"mtime": None, "pipeline": None}


def _read_json_file(path: Path, artifact_name: str) -> dict[str, Any]:
    """Read a JSON artifact safely without exposing internal filesystem paths."""
    path = Path(path)
    if not path.exists():
        raise ModelNotReadyError(
            f"{artifact_name} is not available. Run the model training script before starting the server."
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelNotReadyError(f"{artifact_name} could not be parsed.") from exc


def get_selected_features_config(path: Path = SELECTED_FEATURES_PATH) -> dict[str, Any]:
    """Load selected feature configuration and dynamic form metadata."""
    return _read_json_file(path, "Selected features configuration")


def get_model_metrics(path: Path = METRICS_PATH) -> dict[str, Any]:
    """Load real model evaluation metrics generated at training time."""
    return _read_json_file(path, "Model evaluation metrics")


def get_dataset_summary(path: Path = DATASET_SUMMARY_PATH) -> dict[str, Any]:
    """Load dataset summary and missing-value report generated at training time."""
    return _read_json_file(path, "Dataset summary")


def load_trained_pipeline(model_path: Path = MODEL_PATH) -> Any:
    """Load the Joblib-saved Scikit-learn Pipeline, caching by file modification time."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise ModelNotReadyError(
            "Trained model artifact is not available. Run the model training script first."
        )

    try:
        mtime = model_path.stat().st_mtime
        if _MODEL_CACHE["pipeline"] is None or _MODEL_CACHE["mtime"] != mtime:
            _MODEL_CACHE["pipeline"] = joblib.load(model_path)
            _MODEL_CACHE["mtime"] = mtime
        return _MODEL_CACHE["pipeline"]
    except Exception as exc:
        raise ModelNotReadyError("Trained model artifact could not be loaded.") from exc


def clear_model_cache() -> None:
    """Reset the in-memory model cache (useful for testing)."""
    _MODEL_CACHE["mtime"] = None
    _MODEL_CACHE["pipeline"] = None


def validate_prediction_payload(
    payload: Any,
    selected_features: list[str],
    feature_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly validate user inputs for all selected model features."""
    if not isinstance(payload, dict):
        raise ValidationError({"_form": "Request body must be a JSON object."})

    metadata_map = feature_metadata or FEATURE_METADATA
    cleaned_values: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for feat in selected_features:
        meta = metadata_map.get(feat, FEATURE_METADATA.get(feat, {}))
        label = meta.get("label", feat)
        unit = meta.get("unit", "")
        raw_val = payload.get(feat)

        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
            errors[feat] = f"{label} is required."
            continue

        if feat in {"htn", "dm"}:
            if isinstance(raw_val, bool) or not isinstance(raw_val, str):
                errors[feat] = f"{label} must be 'yes' or 'no'."
                continue
            normalized = raw_val.strip().lower()
            if normalized not in {"yes", "no"}:
                errors[feat] = f"{label} must be 'yes' or 'no'."
                continue
            cleaned_values[feat] = normalized
            continue

        if feat == "al":
            if isinstance(raw_val, bool):
                errors[feat] = f"{label} must be an integer between 0 and 5."
                continue
            try:
                if isinstance(raw_val, str):
                    stripped = raw_val.strip()
                    float_val = float(stripped)
                elif isinstance(raw_val, (int, float)):
                    float_val = float(raw_val)
                else:
                    raise ValueError("Unsupported type")

                if not math.isfinite(float_val) or not float_val.is_integer():
                    errors[feat] = f"{label} must be a whole number between 0 and 5."
                    continue
                int_val = int(float_val)
                if int_val < 0 or int_val > 5:
                    errors[feat] = f"{label} must be between 0 and 5."
                    continue
                cleaned_values[feat] = int_val
            except (ValueError, TypeError):
                errors[feat] = f"{label} must be a whole number between 0 and 5."
            continue

        # Remaining continuous/numeric clinical features
        if isinstance(raw_val, bool):
            errors[feat] = f"{label} must be a valid number."
            continue
        try:
            num_val = float(str(raw_val).strip()) if isinstance(raw_val, str) else float(raw_val)
            if not math.isfinite(num_val):
                raise ValueError("Non-finite value")
        except (ValueError, TypeError):
            errors[feat] = f"{label} must be a valid numeric value."
            continue

        min_val = meta.get("min")
        max_val = meta.get("max")
        if min_val is not None and num_val < float(min_val):
            errors[feat] = f"{label} must be at least {min_val} {unit}.".strip()
            continue
        if max_val is not None and num_val > float(max_val):
            errors[feat] = f"{label} must not exceed {max_val} {unit}.".strip()
            continue

        cleaned_values[feat] = num_val

    if errors:
        raise ValidationError(errors, "Please correct the highlighted validation errors.")

    return cleaned_values


def _build_explanation(
    cleaned_values: dict[str, Any],
    prediction_label: str,
    metrics: dict[str, Any],
    dataset_summary: dict[str, Any],
) -> list[str]:
    """Build transparent, data-grounded explanation points for the prediction output."""
    explanations: list[str] = []
    importances = metrics.get("feature_importances", [])
    stats_map = dataset_summary.get("candidate_features_stats", {})

    top_features = [item["feature"] for item in importances[:4] if item["feature"] in cleaned_values]
    for feat in top_features:
        meta = FEATURE_METADATA.get(feat, {})
        label = meta.get("label", feat)
        unit = meta.get("unit", "")
        val = cleaned_values[feat]
        stat = stats_map.get(feat, {})

        if stat.get("type") == "numeric" and stat.get("median") is not None:
            median = stat["median"]
            comparison = "above" if float(val) > float(median) else ("below" if float(val) < float(median) else "equal to")
            explanations.append(
                f"{label} entered as {val} {unit} ({comparison} the dataset median of {median} {unit})."
            )
        elif feat in {"htn", "dm"}:
            explanations.append(f"{label} recorded as '{str(val).capitalize()}'.")
        else:
            explanations.append(f"{label} entered as {val} {unit}.".strip())

    explanations.append(
        f"Prediction '{prediction_label}' was generated by the Random Forest model using "
        f"{len(cleaned_values)} cross-validation-selected features."
    )
    return explanations


def predict_ckd(payload: Any) -> dict[str, Any]:
    """Validate inputs and execute real Scikit-learn pipeline prediction."""
    selected_cfg = get_selected_features_config()
    selected_features = selected_cfg.get("selected_features", [])
    if not selected_features:
        raise ModelNotReadyError("Selected features list is empty.")

    feature_metadata = selected_cfg.get("feature_metadata", FEATURE_METADATA)
    cleaned_values = validate_prediction_payload(payload, selected_features, feature_metadata)

    pipeline = load_trained_pipeline()
    metrics = get_model_metrics()
    dataset_summary = get_dataset_summary()

    input_df = pd.DataFrame([cleaned_values], columns=selected_features)
    pred_raw = int(pipeline.predict(input_df)[0])
    proba = pipeline.predict_proba(input_df)[0]

    classes = list(pipeline.classes_)
    ckd_idx = classes.index(1)
    non_ckd_idx = classes.index(0)

    ckd_prob = float(proba[ckd_idx])
    non_ckd_prob = float(proba[non_ckd_idx])

    prediction_label = "CKD" if pred_raw == 1 else "Non-CKD"
    confidence_pct = round((ckd_prob if pred_raw == 1 else non_ckd_prob) * 100.0, 2)

    input_summary = []
    for feat in selected_features:
        meta = feature_metadata.get(feat, FEATURE_METADATA.get(feat, {}))
        val = cleaned_values[feat]
        display_val = str(val).capitalize() if feat in {"htn", "dm"} else val
        input_summary.append(
            {
                "feature": feat,
                "label": meta.get("label", feat),
                "value": display_val,
                "unit": meta.get("unit", ""),
            }
        )

    return {
        "prediction": prediction_label,
        "prediction_code": pred_raw,
        "confidence_pct": confidence_pct,
        "probabilities": {
            "ckd": round(ckd_prob * 100.0, 2),
            "non_ckd": round(non_ckd_prob * 100.0, 2),
        },
        "input_summary": input_summary,
        "explanation": _build_explanation(cleaned_values, prediction_label, metrics, dataset_summary),
        "probability_disclaimer": PROBABILITY_DISCLAIMER_TEXT,
        "medical_disclaimer": DISCLAIMER_TEXT,
    }
