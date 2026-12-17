"""Training-only cross-validated feature selection using Random Forest importance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from config import (
    CANDIDATE_FEATURES,
    CV_FOLDS,
    FEATURE_IMPORTANCE_PATH,
    FEATURE_METADATA,
    RANDOM_STATE,
    SELECTED_FEATURES_PATH,
)
from src.preprocessing import build_preprocessor, map_encoded_feature_to_original


def compute_cv_feature_importance(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    candidate_features: list[str] | None = None,
    n_splits: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compute exploratory Random Forest feature importances using training-only CV folds."""
    features = list(candidate_features or CANDIDATE_FEATURES)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    fold_importances: list[dict[str, float]] = []
    for train_idx, _val_idx in cv.split(X_train[features], y_train):
        X_fold = X_train[features].iloc[train_idx]
        y_fold = y_train.iloc[train_idx]

        preprocessor = build_preprocessor(features)
        X_fold_transformed = preprocessor.fit_transform(X_fold)
        encoded_names = list(preprocessor.get_feature_names_out())

        rf = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        rf.fit(X_fold_transformed, y_fold)

        aggregated = {feat: 0.0 for feat in features}
        for enc_name, imp in zip(encoded_names, rf.feature_importances_):
            orig_feat = map_encoded_feature_to_original(enc_name, features)
            if orig_feat in aggregated:
                aggregated[orig_feat] += float(imp)
        fold_importances.append(aggregated)

    imp_df = pd.DataFrame(fold_importances)
    rows = []
    for feat in features:
        meta = FEATURE_METADATA.get(feat, {})
        rows.append(
            {
                "feature": feat,
                "label": meta.get("label", feat),
                "unit": meta.get("unit", ""),
                "mean_cv_importance": float(imp_df[feat].mean()),
                "std_cv_importance": float(imp_df[feat].std(ddof=1)) if len(imp_df) > 1 else 0.0,
            }
        )

    result_df = (
        pd.DataFrame(rows)
        .sort_values(by="mean_cv_importance", ascending=False)
        .reset_index(drop=True)
    )
    result_df["rank"] = np.arange(1, len(result_df) + 1)
    return result_df


def evaluate_feature_subsets_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    ranked_features: list[str],
    min_features: int = 4,
    n_splits: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Evaluate top-k feature subsets strictly via Stratified CV on training data."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    evaluations: list[dict[str, Any]] = []

    for k in range(min_features, len(ranked_features) + 1):
        subset = ranked_features[:k]
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(subset)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        scores = cross_validate(
            pipeline,
            X_train[subset],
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
        evaluations.append(
            {
                "k": int(k),
                "features": list(subset),
                "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
                "cv_precision_mean": round(float(scores["test_precision"].mean()), 4),
                "cv_recall_mean": round(float(scores["test_recall"].mean()), 4),
                "cv_f1_mean": round(float(scores["test_f1"].mean()), 4),
                "cv_roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
            }
        )
    return evaluations


def select_features_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    candidate_features: list[str] | None = None,
    importance_threshold: float = 0.015,
    output_json_path: Path = SELECTED_FEATURES_PATH,
    importance_csv_path: Path = FEATURE_IMPORTANCE_PATH,
) -> dict[str, Any]:
    """Select final features using training-only CV Random Forest importance and subset CV F1."""
    features = list(candidate_features or CANDIDATE_FEATURES)
    importance_df = compute_cv_feature_importance(X_train, y_train, candidate_features=features)
    ranked_features = importance_df["feature"].tolist()

    subset_evaluations = evaluate_feature_subsets_cv(X_train, y_train, ranked_features)

    # Identify subset achieving highest training CV F1-score (ties broken by higher ROC-AUC, then fewer features).
    best_eval = max(
        subset_evaluations,
        key=lambda item: (item["cv_f1_mean"], item["cv_roc_auc_mean"], -item["k"]),
    )
    selected_by_cv = list(best_eval["features"])

    # Also check importance threshold; retain features in the best CV subset that contribute above noise.
    informative_features = [
        row["feature"]
        for _, row in importance_df.iterrows()
        if row["feature"] in selected_by_cv and row["mean_cv_importance"] >= importance_threshold
    ]
    selected_features = informative_features if len(informative_features) >= 4 else selected_by_cv

    # Preserve canonical clinical presentation order from CANDIDATE_FEATURES.
    selected_features = [feat for feat in features if feat in selected_features]

    importance_df["selected"] = importance_df["feature"].isin(selected_features)

    rationale = (
        f"Evaluated all {len(features)} candidate features strictly on the stratified training split "
        f"using {CV_FOLDS}-fold Stratified Cross-Validation with a class-balanced Random Forest "
        f"exploratory classifier (no test data used). Top-{best_eval['k']} ranked features achieved "
        f"the highest CV F1-score ({best_eval['cv_f1_mean']:.4f}) and CV ROC-AUC "
        f"({best_eval['cv_roc_auc_mean']:.4f}); features meeting the >= {importance_threshold:.3f} "
        f"mean importance threshold were retained ({len(selected_features)} features)."
    )

    importance_csv_path = Path(importance_csv_path)
    importance_csv_path.parent.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(importance_csv_path, index=False)

    payload = {
        "selected_features": selected_features,
        "candidate_features": features,
        "selection_method": "Training-only 5-fold Stratified CV Random Forest Feature Importance + Subset CV F1",
        "importance_threshold": importance_threshold,
        "best_cv_subset": best_eval,
        "cv_subset_evaluations": subset_evaluations,
        "exploratory_importances": importance_df.to_dict(orient="records"),
        "selection_rationale": rationale,
        "feature_metadata": {
            feat: FEATURE_METADATA[feat] for feat in selected_features if feat in FEATURE_METADATA
        },
    }

    output_json_path = Path(output_json_path)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload
