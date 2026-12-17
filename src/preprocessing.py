"""Preprocessing pipeline builders using Scikit-learn ColumnTransformer."""

from __future__ import annotations

from typing import Sequence

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC_CANDIDATES = {"age", "bp", "bu", "sc", "hemo", "bgr", "al"}
CATEGORICAL_CANDIDATES = {"htn", "dm"}


def split_feature_types(feature_names: Sequence[str]) -> tuple[list[str], list[str]]:
    """Partition selected feature names into numeric (including ordinal 'al') and categorical."""
    numeric_features = [feat for feat in feature_names if feat in NUMERIC_CANDIDATES]
    categorical_features = [feat for feat in feature_names if feat in CATEGORICAL_CANDIDATES]

    unknown = [
        feat
        for feat in feature_names
        if feat not in NUMERIC_CANDIDATES and feat not in CATEGORICAL_CANDIDATES
    ]
    if unknown:
        raise ValueError(f"Unsupported feature(s) in preprocessing: {unknown}")

    return numeric_features, categorical_features


def build_preprocessor(feature_names: Sequence[str]) -> ColumnTransformer:
    """Construct an unfitted ColumnTransformer for numeric median and categorical mode+OHE."""
    numeric_features, categorical_features = split_feature_types(feature_names)

    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )
        transformers.append(("num", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_features))

    if not transformers:
        raise ValueError("At least one feature is required to build the preprocessor.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def map_encoded_feature_to_original(encoded_name: str, feature_names: Sequence[str]) -> str:
    """Map a ColumnTransformer output feature name back to its original input feature name."""
    if encoded_name.startswith("num__"):
        return encoded_name[len("num__") :]
    if encoded_name.startswith("cat__"):
        raw_part = encoded_name[len("cat__") :]
        for feat in sorted(feature_names, key=len, reverse=True):
            if raw_part == feat or raw_part.startswith(f"{feat}_"):
                return feat
    return encoded_name
