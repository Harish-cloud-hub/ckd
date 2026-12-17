"""Flask application entry point and API routes for RENALAI."""

from __future__ import annotations

import logging
from typing import Any

from flask import Flask, jsonify, render_template, request, send_from_directory

from config import (
    CONFUSION_MATRIX_PATH,
    DISCLAIMER_TEXT,
    OUTPUTS_DIR,
    PROBABILITY_DISCLAIMER_TEXT,
    Config,
)
from src.predictor import (
    ModelNotReadyError,
    ValidationError,
    get_dataset_summary,
    get_model_metrics,
    get_selected_features_config,
    predict_ckd,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("renalai")


def create_app(config_class: type[Config] = Config) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config.from_object(config_class)

    @app.context_processor
    def inject_global_context() -> dict[str, Any]:
        return {
            "app_name": "RENALAI",
            "app_tagline": "Intelligent Kidney Health Prediction",
            "medical_disclaimer": DISCLAIMER_TEXT,
            "probability_disclaimer": PROBABILITY_DISCLAIMER_TEXT,
        }

    def _safe_load_dashboard_context() -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None, str | None]:
        try:
            metrics = get_model_metrics()
            dataset_summary = get_dataset_summary()
            selected_cfg = get_selected_features_config()
            return metrics, dataset_summary, selected_cfg, None
        except ModelNotReadyError as exc:
            return None, None, None, str(exc)

    @app.route("/", methods=["GET"])
    def home() -> str:
        metrics, dataset_summary, selected_cfg, setup_error = _safe_load_dashboard_context()
        return render_template(
            "index.html",
            active_page="home",
            metrics=metrics,
            dataset_summary=dataset_summary,
            selected_cfg=selected_cfg,
            setup_error=setup_error,
        )

    @app.route("/dashboard", methods=["GET"])
    def dashboard() -> str:
        metrics, dataset_summary, selected_cfg, setup_error = _safe_load_dashboard_context()
        return render_template(
            "dashboard.html",
            active_page="dashboard",
            metrics=metrics,
            dataset_summary=dataset_summary,
            selected_cfg=selected_cfg,
            setup_error=setup_error,
        )

    @app.route("/predict", methods=["GET"])
    def predict_page() -> str:
        metrics, _dataset_summary, selected_cfg, setup_error = _safe_load_dashboard_context()
        form_fields = []
        if selected_cfg:
            metadata = selected_cfg.get("feature_metadata", {})
            for feat in selected_cfg.get("selected_features", []):
                if feat in metadata:
                    form_fields.append(metadata[feat])
        return render_template(
            "predict.html",
            active_page="predict",
            form_fields=form_fields,
            selected_cfg=selected_cfg,
            metrics=metrics,
            setup_error=setup_error,
        )

    @app.route("/performance", methods=["GET"])
    def performance_page() -> str:
        metrics, dataset_summary, selected_cfg, setup_error = _safe_load_dashboard_context()
        has_cm_image = CONFUSION_MATRIX_PATH.exists()
        return render_template(
            "performance.html",
            active_page="performance",
            metrics=metrics,
            dataset_summary=dataset_summary,
            selected_cfg=selected_cfg,
            has_cm_image=has_cm_image,
            setup_error=setup_error,
        )

    @app.route("/about", methods=["GET"])
    def about_page() -> str:
        metrics, dataset_summary, selected_cfg, setup_error = _safe_load_dashboard_context()
        return render_template(
            "about.html",
            active_page="about",
            metrics=metrics,
            dataset_summary=dataset_summary,
            selected_cfg=selected_cfg,
            setup_error=setup_error,
        )

    @app.route("/outputs/confusion-matrix.png", methods=["GET"])
    def confusion_matrix_image():
        if not CONFUSION_MATRIX_PATH.exists():
            return jsonify({"error": "Confusion matrix chart is not available."}), 404
        return send_from_directory(str(OUTPUTS_DIR), "confusion_matrix.png")

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        if not request.is_json:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "Request content type must be application/json.",
                    }
                ),
                400,
            )

        payload = request.get_json(silent=True)
        if payload is None:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "Malformed JSON request body.",
                    }
                ),
                400,
            )

        try:
            result = predict_ckd(payload)
            return jsonify({"status": "success", "data": result}), 200
        except ValidationError as exc:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": exc.message,
                        "errors": exc.errors,
                    }
                ),
                400,
            )
        except ModelNotReadyError as exc:
            logger.warning("Model unavailable during /api/predict: %s", exc)
            return jsonify({"status": "error", "message": str(exc)}), 503
        except Exception:
            logger.exception("Unexpected error during /api/predict")
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "An unexpected internal error occurred while processing the prediction.",
                    }
                ),
                500,
            )

    @app.route("/api/model-metrics", methods=["GET"])
    def api_model_metrics():
        try:
            metrics = get_model_metrics()
            selected_cfg = get_selected_features_config()
            return (
                jsonify(
                    {
                        "status": "success",
                        "data": {
                            **metrics,
                            "cv_subset_evaluations": selected_cfg.get("cv_subset_evaluations", []),
                            "exploratory_importances": selected_cfg.get("exploratory_importances", []),
                        },
                    }
                ),
                200,
            )
        except ModelNotReadyError as exc:
            return jsonify({"status": "error", "message": str(exc)}), 503
        except Exception:
            logger.exception("Unexpected error in /api/model-metrics")
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "Unable to retrieve model evaluation metrics.",
                    }
                ),
                500,
            )

    @app.route("/api/dataset-summary", methods=["GET"])
    def api_dataset_summary():
        try:
            summary = get_dataset_summary()
            return jsonify({"status": "success", "data": summary}), 200
        except ModelNotReadyError as exc:
            return jsonify({"status": "error", "message": str(exc)}), 503
        except Exception:
            logger.exception("Unexpected error in /api/dataset-summary")
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "Unable to retrieve dataset summary.",
                    }
                ),
                500,
            )

    @app.errorhandler(404)
    def handle_404(_error):
        if request.path.startswith("/api/"):
            return jsonify({"status": "error", "message": "API endpoint not found."}), 404
        return (
            render_template(
                "error.html",
                active_page="",
                error_code=404,
                error_title="Page Not Found",
                error_message="The requested page could not be found.",
            ),
            404,
        )

    @app.errorhandler(405)
    def handle_405(_error):
        if request.path.startswith("/api/"):
            return jsonify({"status": "error", "message": "HTTP method not allowed."}), 405
        return (
            render_template(
                "error.html",
                active_page="",
                error_code=405,
                error_title="Method Not Allowed",
                error_message="The HTTP method is not supported for this URL.",
            ),
            405,
        )

    @app.errorhandler(500)
    def handle_500(_error):
        if request.path.startswith("/api/"):
            return jsonify({"status": "error", "message": "Internal server error."}), 500
        return (
            render_template(
                "error.html",
                active_page="",
                error_code=500,
                error_title="Internal Server Error",
                error_message="An unexpected error occurred on the server.",
            ),
            500,
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
