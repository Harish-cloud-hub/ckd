"""Automated integration tests for Flask routes and JSON API endpoints."""

from __future__ import annotations

import unittest

from app import create_app


class TestFlaskApplication(unittest.TestCase):
    """Verify web pages, API responses, validation errors, and safe error handling."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    def test_html_pages_return_200(self) -> None:
        for path, expected_text in [
            ("/", b"RENALAI"),
            ("/dashboard", b"Biomedical Analytics Dashboard"),
            ("/predict", b"Chronic Kidney Disease Prediction"),
            ("/performance", b"Model Performance"),
            ("/about", b"About RENALAI"),
            ("/outputs/confusion-matrix.png", b"\x89PNG"),
        ]:
            with self.client.get(path) as resp:
                self.assertEqual(resp.status_code, 200, msg=f"Failed route {path}")
                self.assertIn(expected_text, resp.data)

    def test_api_dataset_summary(self) -> None:
        resp = self.client.get("/api/dataset-summary")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["status"], "success")
        self.assertEqual(body["data"]["total_records"], 400)
        self.assertEqual(body["data"]["ckd_records"], 250)
        self.assertEqual(body["data"]["notckd_records"], 150)

    def test_api_model_metrics(self) -> None:
        resp = self.client.get("/api/model-metrics")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["status"], "success")
        self.assertIn("test_metrics", body["data"])
        self.assertIn("feature_importances", body["data"])
        self.assertIn("confusion_matrix", body["data"])

    def test_api_predict_valid_and_invalid(self) -> None:
        valid_payload = {
            "bu": 36,
            "sc": 1.2,
            "hemo": 15.4,
            "htn": "no",
            "dm": "no",
            "al": 0,
        }
        resp = self.client.post("/api/predict", json=valid_payload)
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["status"], "success")
        self.assertIn(body["data"]["prediction"], {"CKD", "Non-CKD"})
        self.assertIn("medical_disclaimer", body["data"])

        invalid_payload = {
            "bu": -10,
            "sc": "abc",
            "hemo": 14.0,
            "htn": "invalid",
            "dm": "no",
            "al": 9,
        }
        resp_bad = self.client.post("/api/predict", json=invalid_payload)
        self.assertEqual(resp_bad.status_code, 400)
        body_bad = resp_bad.get_json()
        self.assertEqual(body_bad["status"], "error")
        self.assertIn("errors", body_bad)
        for field in ("bu", "sc", "htn", "al"):
            self.assertIn(field, body_bad["errors"])

    def test_api_rejects_non_json_and_404_safe(self) -> None:
        resp = self.client.post("/api/predict", data="not json", content_type="text/plain")
        self.assertEqual(resp.status_code, 400)
        body = resp.get_json()
        self.assertEqual(body["status"], "error")

        resp_404 = self.client.get("/api/does-not-exist")
        self.assertEqual(resp_404.status_code, 404)
        self.assertEqual(resp_404.get_json()["status"], "error")


if __name__ == "__main__":
    unittest.main()
