"""End-to-end training pipeline for RENALAI Chronic Kidney Disease prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from config import (
    CANDIDATE_FEATURES,
    CV_FOLDS,
    MODEL_PATH,
    POSITIVE_LABEL,
    RANDOM_STATE,
    RAW_DATASET_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_loader import prepare_and_save_dataset
from src.evaluation import evaluate_and_save_results
from src.feature_selection import select_features_cv
from src.preprocessing import build_preprocessor


def train_renalai_model(
    raw_dataset_path: Path = RAW_DATASET_PATH,
    model_path: Path = MODEL_PATH,
) -> dict[str, Any]:
    """Run data cleaning, training-only feature selection, model training, and evaluation."""
    cleaned_df, missing_report_df, dataset_summary = prepare_and_save_dataset(
        raw_path=raw_dataset_path
    )

    X = cleaned_df[CANDIDATE_FEATURES].copy()
    y = (cleaned_df[TARGET_COLUMN] == POSITIVE_LABEL).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    selection_result = select_features_cv(X_train, y_train, candidate_features=CANDIDATE_FEATURES)
    selected_features = selection_result["selected_features"]

    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(selected_features)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_validate(
        final_pipeline,
        X_train[selected_features],
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
        },
        n_jobs=-1,
    )

    cv_metrics = {
        "n_splits": CV_FOLDS,
        "accuracy_mean": round(float(cv_scores["test_accuracy"].mean()), 4),
        "accuracy_std": round(float(cv_scores["test_accuracy"].std(ddof=1)), 4),
        "precision_mean": round(float(cv_scores["test_precision"].mean()), 4),
        "precision_std": round(float(cv_scores["test_precision"].std(ddof=1)), 4),
        "recall_mean": round(float(cv_scores["test_recall"].mean()), 4),
        "recall_std": round(float(cv_scores["test_recall"].std(ddof=1)), 4),
        "f1_mean": round(float(cv_scores["test_f1"].mean()), 4),
        "f1_std": round(float(cv_scores["test_f1"].std(ddof=1)), 4),
        "roc_auc_mean": round(float(cv_scores["test_roc_auc"].mean()), 4),
        "roc_auc_std": round(float(cv_scores["test_roc_auc"].std(ddof=1)), 4),
    }

    final_pipeline.fit(X_train[selected_features], y_train)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, model_path)

    metrics_payload = evaluate_and_save_results(
        pipeline=final_pipeline,
        X_test=X_test,
        y_test=y_test,
        selected_features=selected_features,
        cv_metrics=cv_metrics,
        train_size=len(X_train),
        test_size_count=len(X_test),
        selection_rationale=selection_result["selection_rationale"],
    )

    return {
        "dataset_summary": dataset_summary,
        "missing_report_rows": len(missing_report_df),
        "selection_result": selection_result,
        "metrics": metrics_payload,
        "model_path": str(model_path),
    }


if __name__ == "__main__":
    summary = train_renalai_model()
    tm = summary["metrics"]["test_metrics"]
    print("RENALAI Training Complete")
    print(f"Dataset parser used : {summary['dataset_summary']['parser_used']}")
    print(
        f"Records             : {summary['dataset_summary']['total_records']} "
        f"(CKD={summary['dataset_summary']['ckd_records']}, "
        f"Non-CKD={summary['dataset_summary']['notckd_records']})"
    )
    print(f"Selected features   : {summary['selection_result']['selected_features']}")
    print(
        f"Test Metrics        : Acc={tm['accuracy']:.4f}, Prec={tm['precision']:.4f}, "
        f"Rec={tm['recall']:.4f}, F1={tm['f1_score']:.4f}, AUC={tm['roc_auc']:.4f}"
    )
