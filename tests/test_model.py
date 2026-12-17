"""Automated tests for trained Random Forest pipeline, metrics, and input validation."""

from __future__ import annotations

import unittest

from sklearn.pipeline import Pipeline

from config import (
    CANDIDATE_FEATURES,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    FEATURE_IMPORTANCE_PATH,
    MODEL_PATH,
)
from src.predictor import (
    ValidationError,
    get_dataset_summary,
    get_model_metrics,
    get_selected_features_config,
    load_trained_pipeline,
    predict_ckd,
    validate_prediction_payload,
)


class TestModelAndPrediction(unittest.TestCase):
    """Verify saved Joblib model pipeline, real metrics, and strict input validation."""

    def test_saved_artifacts_exist_and_load(self) -> None:
        self.assertTrue(MODEL_PATH.exists())
        self.assertTrue(FEATURE_IMPORTANCE_PATH.exists())
        self.assertTrue(CLASSIFICATION_REPORT_PATH.exists())
        self.assertTrue(CONFUSION_MATRIX_PATH.exists())

        pipeline = load_trained_pipeline()
        self.assertIsInstance(pipeline, Pipeline)
        self.assertIn("preprocessor", pipeline.named_steps)
        self.assertIn("classifier", pipeline.named_steps)
        self.assertEqual(pipeline.named_steps["classifier"].class_weight, "balanced")

    def test_selected_features_and_metrics_integrity(self) -> None:
        selected_cfg = get_selected_features_config()
        selected_features = selected_cfg["selected_features"]
        self.assertGreaterEqual(len(selected_features), 4)
        for feat in selected_features:
            self.assertIn(feat, CANDIDATE_FEATURES)

        metrics = get_model_metrics()
        tm = metrics["test_metrics"]
        for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
            self.assertGreaterEqual(tm[key], 0.0)
            self.assertLessEqual(tm[key], 1.0)

        cm = metrics["confusion_matrix"]
        self.assertEqual(cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"], metrics["test_samples"])

        summary = get_dataset_summary()
        self.assertEqual(summary["total_records"], 400)
        self.assertEqual(summary["ckd_records"] + summary["notckd_records"], 400)

    def test_real_predictions_for_ckd_and_non_ckd_profiles(self) -> None:
        ckd_profile = {
            "bu": 107,
            "sc": 7.2,
            "hemo": 9.5,
            "htn": "yes",
            "dm": "yes",
            "al": 3,
        }
        non_ckd_profile = {
            "bu": 25,
            "sc": 0.8,
            "hemo": 15.8,
            "htn": "no",
            "dm": "no",
            "al": 0,
        }

        res_ckd = predict_ckd(ckd_profile)
        self.assertEqual(res_ckd["prediction"], "CKD")
        self.assertAlmostEqual(
            res_ckd["probabilities"]["ckd"] + res_ckd["probabilities"]["non_ckd"],
            100.0,
            places=1,
        )

        res_non = predict_ckd(non_ckd_profile)
        self.assertEqual(res_non["prediction"], "Non-CKD")
        self.assertAlmostEqual(
            res_non["probabilities"]["ckd"] + res_non["probabilities"]["non_ckd"],
            100.0,
            places=1,
        )

    def test_strict_validation_rejects_invalid_inputs(self) -> None:
        selected_features = get_selected_features_config()["selected_features"]

        invalid_cases = [
            {},  # empty
            {"bu": -5, "sc": 1.0, "hemo": 14.0, "htn": "no", "dm": "no", "al": 0},
            {"bu": 30, "sc": 1.0, "hemo": 99.0, "htn": "no", "dm": "no", "al": 0},
            {"bu": 30, "sc": 1.0, "hemo": 14.0, "htn": "maybe", "dm": "no", "al": 0},
            {"bu": 30, "sc": 1.0, "hemo": 14.0, "htn": "no", "dm": "no", "al": 7},
            {"bu": 30, "sc": 1.0, "hemo": 14.0, "htn": "no", "dm": "no", "al": 2.5},
            {"bu": True, "sc": 1.0, "hemo": 14.0, "htn": "no", "dm": "no", "al": 0},
        ]

        for bad_payload in invalid_cases:
            with self.assertRaises(ValidationError):
                validate_prediction_payload(bad_payload, selected_features)


if __name__ == "__main__":
    unittest.main()
