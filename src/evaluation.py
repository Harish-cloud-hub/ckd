"""Model evaluation, confusion matrix visualization, and metrics persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from config import (
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    DISCLAIMER_TEXT,
    FEATURE_IMPORTANCE_PATH,
    FEATURE_METADATA,
    METRICS_PATH,
    PROBABILITY_DISCLAIMER_TEXT,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.preprocessing import map_encoded_feature_to_original


def extract_pipeline_feature_importances(
    pipeline: Pipeline,
    selected_features: list[str],
) -> list[dict[str, Any]]:
    """Aggregate Random Forest feature importances back to original selected features."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    encoded_names = list(preprocessor.get_feature_names_out())

    aggregated = {feat: 0.0 for feat in selected_features}
    for enc_name, imp in zip(encoded_names, classifier.feature_importances_):
        orig = map_encoded_feature_to_original(enc_name, selected_features)
        if orig in aggregated:
            aggregated[orig] += float(imp)

    rows = []
    for feat, imp in sorted(aggregated.items(), key=lambda x: x[1], reverse=True):
        meta = FEATURE_METADATA.get(feat, {})
        rows.append(
            {
                "feature": feat,
                "label": meta.get("label", feat),
                "unit": meta.get("unit", ""),
                "importance": round(float(imp), 6),
            }
        )
    return rows


def save_confusion_matrix_plot(
    cm: np.ndarray,
    output_path: Path = CONFUSION_MATRIX_PATH,
) -> None:
    """Render and save a clean confusion matrix PNG using Matplotlib."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="PuBu")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    class_names = ["Non-CKD (0)", "CKD (1)"]
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Actual Class",
        xlabel="Predicted Class",
        title="RENALAI — Test Set Confusion Matrix",
    )
    ax.title.set_color("#0B2545")
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_color("#0B2545")
    ax.yaxis.label.set_color("#0B2545")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    total = int(cm.sum())
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            pct = (val / total * 100.0) if total else 0.0
            ax.text(
                j,
                i,
                f"{val}\n({pct:.1f}%)",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="white" if val > thresh else "#0B2545",
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def evaluate_and_save_results(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    selected_features: list[str],
    cv_metrics: dict[str, Any],
    train_size: int,
    test_size_count: int,
    selection_rationale: str,
    metrics_path: Path = METRICS_PATH,
    report_path: Path = CLASSIFICATION_REPORT_PATH,
    cm_plot_path: Path = CONFUSION_MATRIX_PATH,
    feature_importance_csv_path: Path = FEATURE_IMPORTANCE_PATH,
) -> dict[str, Any]:
    """Compute held-out test metrics, save report/plots/JSON, and return metrics dictionary."""
    y_pred = pipeline.predict(X_test[selected_features])
    y_prob = pipeline.predict_proba(X_test[selected_features])[:, 1]

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_prob))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    report_text = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Non-CKD", "CKD"],
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Non-CKD", "CKD"],
        output_dict=True,
        zero_division=0,
    )

    final_importances = extract_pipeline_feature_importances(pipeline, selected_features)

    # Update outputs/feature_importance.csv with final model importance column if file exists.
    feature_importance_csv_path = Path(feature_importance_csv_path)
    if feature_importance_csv_path.exists():
        imp_csv = pd.read_csv(feature_importance_csv_path)
        final_map = {item["feature"]: item["importance"] for item in final_importances}
        imp_csv["final_model_importance"] = imp_csv["feature"].map(final_map).fillna(0.0)
        imp_csv.to_csv(feature_importance_csv_path, index=False)

    save_confusion_matrix_plot(cm, cm_plot_path)

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    full_report_txt = (
        "RENALAI - Random Forest Classifier Evaluation Report\n"
        "=" * 56 + "\n"
        f"Generated (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
        f"Train Samples: {train_size} | Test Samples: {test_size_count} "
        f"(Stratified Split, test_size={TEST_SIZE}, random_state={RANDOM_STATE})\n"
        f"Selected Features ({len(selected_features)}): {', '.join(selected_features)}\n\n"
        "Held-Out Test Classification Report:\n"
        f"{report_text}\n"
        "Confusion Matrix (rows=Actual [Non-CKD, CKD], cols=Predicted [Non-CKD, CKD]):\n"
        f"[[{tn}, {fp}], [{fn}, {tp}]]\n\n"
        f"ROC-AUC (Test): {roc_auc:.4f}\n"
        f"5-Fold Training CV F1 (Mean +/- Std): "
        f"{cv_metrics['f1_mean']:.4f} +/- {cv_metrics['f1_std']:.4f}\n\n"
        f"Feature Selection Rationale:\n{selection_rationale}\n\n"
        f"Note: {PROBABILITY_DISCLAIMER_TEXT}\n"
        f"Disclaimer: {DISCLAIMER_TEXT}\n"
    )
    report_path.write_text(full_report_txt, encoding="utf-8")

    metrics_payload: dict[str, Any] = {
        "model_name": "Random Forest Classifier",
        "algorithm": "RandomForestClassifier (n_estimators=200, class_weight='balanced')",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "test_size_ratio": TEST_SIZE,
        "train_samples": int(train_size),
        "test_samples": int(test_size_count),
        "selected_features": selected_features,
        "selected_features_count": len(selected_features),
        "test_metrics": {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
        },
        "cv_metrics": cv_metrics,
        "confusion_matrix": {
            "labels": ["Non-CKD", "CKD"],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "classification_report_text": report_text,
        "classification_report": report_dict,
        "feature_importances": final_importances,
        "selection_rationale": selection_rationale,
        "probability_disclaimer": PROBABILITY_DISCLAIMER_TEXT,
        "medical_disclaimer": DISCLAIMER_TEXT,
    }

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    return metrics_payload
