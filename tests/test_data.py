"""Automated tests for ARFF dataset loading, cleaning, and validation."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from config import CLEANED_DATASET_PATH, EXPECTED_DATASET_COLUMNS, RAW_DATASET_PATH
from src.data_loader import (
    clean_ckd_dataframe,
    generate_missing_report,
    load_raw_arff,
    validate_dataset_columns,
)


class TestCKDDataPipeline(unittest.TestCase):
    """Verify authentic UCI CKD dataset loading and cleaning."""

    def test_raw_arff_loads_400_records(self) -> None:
        raw_df, parser_used = load_raw_arff(RAW_DATASET_PATH)
        self.assertEqual(len(raw_df), 400)
        self.assertEqual(len(raw_df.columns), 25)
        self.assertIn(parser_used, {"scipy.io.arff", "tolerant_manual_arff_parser"})

    def test_cleaning_preserves_shape_and_types(self) -> None:
        raw_df, _ = load_raw_arff(RAW_DATASET_PATH)
        cleaned_df = clean_ckd_dataframe(raw_df)

        self.assertEqual(list(cleaned_df.columns), EXPECTED_DATASET_COLUMNS)
        self.assertEqual(len(cleaned_df), 400)
        self.assertEqual(int((cleaned_df["class"] == "ckd").sum()), 250)
        self.assertEqual(int((cleaned_df["class"] == "notckd").sum()), 150)

        # 'al' must be ordinal numeric
        self.assertTrue(pd.api.types.is_numeric_dtype(cleaned_df["al"]))
        non_null_al = cleaned_df["al"].dropna()
        self.assertTrue(((non_null_al >= 0) & (non_null_al <= 5)).all())

        # No stray whitespace or '?' strings should remain in categorical columns
        for col in ["htn", "dm", "class"]:
            non_null = cleaned_df[col].dropna().astype(str)
            self.assertFalse((non_null == "?").any())
            self.assertTrue((non_null == non_null.str.strip()).all())

    def test_missing_report_and_saved_cleaned_csv(self) -> None:
        self.assertTrue(CLEANED_DATASET_PATH.exists())
        cleaned_df = pd.read_csv(CLEANED_DATASET_PATH)
        report_df = generate_missing_report(cleaned_df)
        self.assertEqual(len(report_df), 25)
        self.assertGreater(int(report_df["missing_count"].sum()), 0)

    def test_validate_columns_rejects_incomplete_schema(self) -> None:
        bad_df = pd.DataFrame({"age": [45], "bp": [80]})
        with self.assertRaises(ValueError):
            validate_dataset_columns(bad_df)

    def test_missing_dataset_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_raw_arff(Path("data/raw/nonexistent_dataset.arff"))


if __name__ == "__main__":
    unittest.main()
