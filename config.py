"""Application configuration for RENALAI."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_DATASET_PATH = DATA_RAW_DIR / "chronic_kidney_disease.arff"
CLEANED_DATASET_PATH = DATA_PROCESSED_DIR / "chronic_kidney_disease_cleaned.csv"
MISSING_REPORT_PATH = DATA_PROCESSED_DIR / "missing_values_report.csv"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "renalai_model.pkl"
SELECTED_FEATURES_PATH = MODELS_DIR / "selected_features.json"
METRICS_PATH = MODELS_DIR / "metrics.json"
DATASET_SUMMARY_PATH = MODELS_DIR / "dataset_summary.json"

OUTPUTS_DIR = BASE_DIR / "outputs"
FEATURE_IMPORTANCE_PATH = OUTPUTS_DIR / "feature_importance.csv"
CLASSIFICATION_REPORT_PATH = OUTPUTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

TARGET_COLUMN = "class"
POSITIVE_LABEL = "ckd"
NEGATIVE_LABEL = "notckd"

EXPECTED_DATASET_COLUMNS = [
    "age",
    "bp",
    "sg",
    "al",
    "su",
    "rbc",
    "pc",
    "pcc",
    "ba",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
    "pcv",
    "wbcc",
    "rbcc",
    "htn",
    "dm",
    "cad",
    "appet",
    "pe",
    "ane",
    "class",
]

CANDIDATE_FEATURES = [
    "age",
    "bp",
    "bu",
    "sc",
    "hemo",
    "bgr",
    "htn",
    "dm",
    "al",
]

FEATURE_METADATA = {
    "age": {
        "name": "age",
        "label": "Age",
        "unit": "years",
        "input_type": "number",
        "step": "1",
        "min": 1,
        "max": 120,
        "placeholder": "e.g. 48",
        "description": "Patient age in years (1 - 120).",
    },
    "bp": {
        "name": "bp",
        "label": "Blood Pressure",
        "unit": "mmHg",
        "input_type": "number",
        "step": "1",
        "min": 30,
        "max": 260,
        "placeholder": "e.g. 80",
        "description": "Diastolic blood pressure in mmHg (30 - 260).",
    },
    "bu": {
        "name": "bu",
        "label": "Blood Urea",
        "unit": "mg/dL",
        "input_type": "number",
        "step": "0.1",
        "min": 1,
        "max": 500,
        "placeholder": "e.g. 36",
        "description": "Blood urea nitrogen / blood urea in mg/dL (1 - 500).",
    },
    "sc": {
        "name": "sc",
        "label": "Serum Creatinine",
        "unit": "mg/dL",
        "input_type": "number",
        "step": "0.01",
        "min": 0.1,
        "max": 80,
        "placeholder": "e.g. 1.2",
        "description": "Serum creatinine level in mg/dL (0.1 - 80).",
    },
    "hemo": {
        "name": "hemo",
        "label": "Hemoglobin",
        "unit": "g/dL",
        "input_type": "number",
        "step": "0.1",
        "min": 2.0,
        "max": 25.0,
        "placeholder": "e.g. 15.4",
        "description": "Hemoglobin concentration in g/dL (2.0 - 25.0).",
    },
    "bgr": {
        "name": "bgr",
        "label": "Blood Glucose Random",
        "unit": "mg/dL",
        "input_type": "number",
        "step": "1",
        "min": 20,
        "max": 800,
        "placeholder": "e.g. 121",
        "description": "Random blood glucose in mg/dL (20 - 800).",
    },
    "htn": {
        "name": "htn",
        "label": "Hypertension",
        "unit": "Yes / No",
        "input_type": "select",
        "options": [
            {"value": "no", "label": "No"},
            {"value": "yes", "label": "Yes"},
        ],
        "description": "History of hypertension (yes or no).",
    },
    "dm": {
        "name": "dm",
        "label": "Diabetes Mellitus",
        "unit": "Yes / No",
        "input_type": "select",
        "options": [
            {"value": "no", "label": "No"},
            {"value": "yes", "label": "Yes"},
        ],
        "description": "History of diabetes mellitus (yes or no).",
    },
    "al": {
        "name": "al",
        "label": "Albumin Category",
        "unit": "0-5 scale",
        "input_type": "select",
        "min": 0,
        "max": 5,
        "options": [
            {"value": "0", "label": "0 (None / Trace)"},
            {"value": "1", "label": "1 (Mild)"},
            {"value": "2", "label": "2 (Moderate)"},
            {"value": "3", "label": "3 (Elevated)"},
            {"value": "4", "label": "4 (High)"},
            {"value": "5", "label": "5 (Very High)"},
        ],
        "description": "Urine dipstick albumin category (ordinal 0 to 5; not quantitative uACR).",
    },
}

DISCLAIMER_TEXT = (
    "This application is an academic AI/ML project. Its prediction is not a "
    "medical diagnosis. Consult a qualified healthcare professional for medical evaluation."
)

PROBABILITY_DISCLAIMER_TEXT = (
    "Model probability estimates reflect Random Forest tree-vote proportions on "
    "this 400-record dataset and are not clinically calibrated or validated risk scores."
)


class Config:
    """Base Flask configuration loaded from environment variables."""

    SECRET_KEY = os.environ.get("SECRET_KEY", "renalai-dev-secret-change-in-production")
    DEBUG = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    TESTING = False
    HOST = os.environ.get("HOST", "0.0.0.0")
    PORT = int(os.environ.get("PORT", 5000))
    JSON_SORT_KEYS = False
