"""Dataset loading, ARFF parsing, cleaning, validation, and summary reporting."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import arff

from config import (
    CANDIDATE_FEATURES,
    CLEANED_DATASET_PATH,
    DATASET_SUMMARY_PATH,
    EXPECTED_DATASET_COLUMNS,
    FEATURE_METADATA,
    MISSING_REPORT_PATH,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    RAW_DATASET_PATH,
    TARGET_COLUMN,
)

NUMERIC_COLUMNS = [
    "age",
    "bp",
    "sg",
    "al",
    "su",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
    "pcv",
    "wbcc",
    "rbcc",
]

CATEGORICAL_COLUMNS = [
    "rbc",
    "pc",
    "pcc",
    "ba",
    "htn",
    "dm",
    "cad",
    "appet",
    "pe",
    "ane",
    "class",
]

MISSING_TOKENS = {"", "?", "na", "n/a", "nan", "none", "null"}


def _decode_and_strip(value: Any) -> Any:
    """Decode ARFF byte literals and strip accidental whitespace."""
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.lower() in MISSING_TOKENS:
            return np.nan
        return cleaned
    if pd.isna(value):
        return np.nan
    return value


def _parse_arff_manual(filepath: Path) -> pd.DataFrame:
    """Parse an ARFF file tolerantly when scipy.io.arff fails on formatting quirks."""
    text = filepath.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    attributes: list[str] = []
    data_rows: list[list[Any]] = []
    in_data_section = False

    attr_pattern = re.compile(r"^@attribute\s+(['\"]?)([^'\"]+?)\1\s+", re.IGNORECASE)

    for line_num, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue

        if not in_data_section:
            lower = line.lower()
            if lower.startswith("@data"):
                in_data_section = True
                continue
            if lower.startswith("@attribute"):
                match = attr_pattern.match(line)
                if not match:
                    raise ValueError(f"Unable to parse @attribute on line {line_num}: {line}")
                attributes.append(match.group(2).strip())
            continue

        parts = [cell.strip() for cell in raw_line.split(",")]
        # UCI CKD ARFF has occasional trailing commas (lines 99, 102) or an
        # accidental double comma ',,' (line 399) yielding 26 tokens with one empty token.
        if len(parts) == len(attributes) + 1:
            if parts[-1] == "":
                parts = parts[:-1]
            elif "" in parts:
                empty_idx = parts.index("")
                parts.pop(empty_idx)

        if len(parts) != len(attributes):
            raise ValueError(
                f"ARFF row column mismatch on line {line_num}: "
                f"expected {len(attributes)} columns, found {len(parts)}."
            )

        cleaned_row = [_decode_and_strip(cell) for cell in parts]
        data_rows.append(cleaned_row)

    if not attributes or not in_data_section:
        raise ValueError("Invalid ARFF file: missing @attribute or @data section.")

    return pd.DataFrame(data_rows, columns=attributes)


def load_raw_arff(filepath: Path = RAW_DATASET_PATH) -> tuple[pd.DataFrame, str]:
    """Load the raw UCI CKD ARFF dataset using scipy first, then a tolerant manual parser."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{filepath}'. "
            "Place the official UCI Chronic Kidney Disease ARFF file at "
            "'data/raw/chronic_kidney_disease.arff' and retry."
        )

    try:
        data, _meta = arff.loadarff(str(filepath))
        df = pd.DataFrame(data)
        for col in df.columns:
            df[col] = df[col].map(_decode_and_strip)
        return df, "scipy.io.arff"
    except Exception:
        df = _parse_arff_manual(filepath)
        return df, "tolerant_manual_arff_parser"


def validate_dataset_columns(df: pd.DataFrame) -> None:
    """Ensure all expected UCI CKD columns are present in the loaded DataFrame."""
    normalized_cols = [str(col).strip() for col in df.columns]
    df.columns = normalized_cols
    missing = [col for col in EXPECTED_DATASET_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset validation failed. Missing expected columns: {', '.join(missing)}"
        )


def clean_ckd_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean whitespace, missing tokens, numeric dtypes, and categorical labels."""
    cleaned = df.copy()
    validate_dataset_columns(cleaned)

    for col in cleaned.columns:
        cleaned[col] = cleaned[col].map(_decode_and_strip)

    for col in NUMERIC_COLUMNS:
        non_null_mask = cleaned[col].notna()
        if non_null_mask.any():
            converted = pd.to_numeric(cleaned.loc[non_null_mask, col], errors="raise")
            cleaned.loc[non_null_mask, col] = converted
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    for col in CATEGORICAL_COLUMNS:
        non_null_mask = cleaned[col].notna()
        cleaned.loc[non_null_mask, col] = (
            cleaned.loc[non_null_mask, col].astype(str).str.strip().str.lower()
        )

    if cleaned[TARGET_COLUMN].isna().any():
        raise ValueError("Target column 'class' contains missing values.")

    valid_targets = {POSITIVE_LABEL, NEGATIVE_LABEL}
    observed_targets = set(cleaned[TARGET_COLUMN].unique())
    unexpected = observed_targets - valid_targets
    if unexpected:
        raise ValueError(
            f"Unexpected target labels found in '{TARGET_COLUMN}': {sorted(unexpected)}"
        )

    return cleaned


def generate_missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Build a per-column missing-value report sorted by missing count descending."""
    total_rows = len(df)
    records: list[dict[str, Any]] = []
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        non_missing_count = int(total_rows - missing_count)
        missing_pct = round((missing_count / total_rows) * 100.0, 2) if total_rows else 0.0
        records.append(
            {
                "column": col,
                "label": FEATURE_METADATA.get(col, {}).get("label", col.upper()),
                "dtype": str(df[col].dtype),
                "non_missing_count": non_missing_count,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
            }
        )
    report_df = pd.DataFrame(records).sort_values(
        by=["missing_count", "column"], ascending=[False, True]
    )
    return report_df.reset_index(drop=True)


def build_dataset_summary(
    df: pd.DataFrame,
    missing_report_df: pd.DataFrame,
    parser_used: str,
) -> dict[str, Any]:
    """Compute real dataset summary statistics for storage and API/dashboard use."""
    total_records = int(len(df))
    ckd_records = int((df[TARGET_COLUMN] == POSITIVE_LABEL).sum())
    notckd_records = int((df[TARGET_COLUMN] == NEGATIVE_LABEL).sum())
    ckd_pct = round((ckd_records / total_records) * 100.0, 2) if total_records else 0.0
    notckd_pct = round((notckd_records / total_records) * 100.0, 2) if total_records else 0.0

    candidate_stats: dict[str, Any] = {}
    for feat in CANDIDATE_FEATURES:
        series = df[feat]
        missing_cnt = int(series.isna().sum())
        if pd.api.types.is_numeric_dtype(series):
            valid = series.dropna()
            candidate_stats[feat] = {
                "type": "numeric",
                "missing_count": missing_cnt,
                "min": round(float(valid.min()), 3) if not valid.empty else None,
                "median": round(float(valid.median()), 3) if not valid.empty else None,
                "mean": round(float(valid.mean()), 3) if not valid.empty else None,
                "max": round(float(valid.max()), 3) if not valid.empty else None,
            }
        else:
            counts = series.dropna().value_counts().to_dict()
            candidate_stats[feat] = {
                "type": "categorical",
                "missing_count": missing_cnt,
                "counts": {str(k): int(v) for k, v in counts.items()},
            }

    return {
        "dataset_name": "UCI Chronic Kidney Disease (ID 336)",
        "parser_used": parser_used,
        "total_records": total_records,
        "total_attributes": int(len(df.columns) - 1),
        "ckd_records": ckd_records,
        "notckd_records": notckd_records,
        "ckd_percentage": ckd_pct,
        "notckd_percentage": notckd_pct,
        "missing_values_total": int(df.isna().sum().sum()),
        "complete_records": int(df.dropna().shape[0]),
        "missing_report": missing_report_df.to_dict(orient="records"),
        "candidate_features_stats": candidate_stats,
    }


def prepare_and_save_dataset(
    raw_path: Path = RAW_DATASET_PATH,
    cleaned_path: Path = CLEANED_DATASET_PATH,
    missing_report_path: Path = MISSING_REPORT_PATH,
    summary_path: Path = DATASET_SUMMARY_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load raw ARFF, clean data, generate reports, and persist processed outputs."""
    raw_df, parser_used = load_raw_arff(raw_path)
    cleaned_df = clean_ckd_dataframe(raw_df)
    missing_report_df = generate_missing_report(cleaned_df)
    summary = build_dataset_summary(cleaned_df, missing_report_df, parser_used)

    cleaned_path = Path(cleaned_path)
    missing_report_path = Path(missing_report_path)
    summary_path = Path(summary_path)

    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    missing_report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    cleaned_df.to_csv(cleaned_path, index=False)
    missing_report_df.to_csv(missing_report_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return cleaned_df, missing_report_df, summary


def load_cleaned_dataset(cleaned_path: Path = CLEANED_DATASET_PATH) -> pd.DataFrame:
    """Load the cleaned CSV dataset from disk, or raise if not yet generated."""
    cleaned_path = Path(cleaned_path)
    if not cleaned_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at '{cleaned_path}'. Run training pipeline first."
        )
    return pd.read_csv(cleaned_path)
