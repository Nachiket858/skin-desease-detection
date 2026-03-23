"""
Flask routes for the Skin Disease Detection web application.
"""
import logging
import traceback

from flask import Blueprint, render_template, request, jsonify, redirect, url_for

from .utils import validate_and_open_image, image_to_base64
from model.model_loader import get_model_info
from model.predictor import predict

logger = logging.getLogger(__name__)

main_bp = Blueprint("main", __name__)


# ── Index / Upload ────────────────────────────────────────────────────────────

@main_bp.route("/", methods=["GET"])
def index():
    return render_template("index.html")


# ── Predict ───────────────────────────────────────────────────────────────────

@main_bp.route("/predict", methods=["POST"])
def predict_route():
    # ── Validate upload ─────────────────────────────────────────────────
    if "file" not in request.files:
        return render_template(
            "error.html",
            error_title="No File Provided",
            error_message="Please select an image file to upload.",
        ), 400

    file = request.files["file"]

    if file.filename == "":
        return render_template(
            "error.html",
            error_title="Empty File",
            error_message="The uploaded file appears to be empty.",
        ), 400

    # ── Open & validate image ────────────────────────────────────────────
    try:
        image = validate_and_open_image(file)
    except ValueError as exc:
        return render_template(
            "error.html",
            error_title="Invalid Image",
            error_message=str(exc),
        ), 400

    # ── Run inference ────────────────────────────────────────────────────
    try:
        top_k = int(request.form.get("top_k", 5))
        top_k = max(1, min(top_k, 10))
        predictions = predict(image, top_k=top_k)
    except Exception as exc:
        logger.error("Inference error: %s\n%s", exc, traceback.format_exc())
        return render_template(
            "error.html",
            error_title="Inference Failed",
            error_message="An error occurred during model inference. Please try again.",
        ), 500

    # ── Encode image for display ─────────────────────────────────────────
    img_data_uri = image_to_base64(image)

    top_prediction = predictions[0]

    return render_template(
        "result.html",
        predictions=predictions,
        top_prediction=top_prediction,
        image_data=img_data_uri,
        filename=file.filename,
    )


# ── About ─────────────────────────────────────────────────────────────────────

@main_bp.route("/about")
def about():
    model_info = get_model_info()
    return render_template("about.html", model_info=model_info)


# ── API endpoint (JSON) ───────────────────────────────────────────────────────

@main_bp.route("/api/predict", methods=["POST"])
def api_predict():
    """
    REST API endpoint for programmatic access.

    Accepts multipart/form-data with a 'file' field.
    Returns JSON with top-k predictions.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]

    try:
        image = validate_and_open_image(file)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        top_k = int(request.args.get("top_k", 5))
        predictions = predict(image, top_k=top_k)
        return jsonify({"predictions": predictions, "status": "success"})
    except Exception as exc:
        logger.error("API inference error: %s", exc)
        return jsonify({"error": "Inference failed", "detail": str(exc)}), 500


# ── 404 / 500 handlers ────────────────────────────────────────────────────────

@main_bp.app_errorhandler(404)
def not_found(e):
    return render_template(
        "error.html",
        error_title="Page Not Found",
        error_message="The page you requested does not exist.",
    ), 404


@main_bp.app_errorhandler(413)
def too_large(e):
    return render_template(
        "error.html",
        error_title="File Too Large",
        error_message="The uploaded file exceeds the 16 MB limit.",
    ), 413


@main_bp.app_errorhandler(500)
def server_error(e):
    return render_template(
        "error.html",
        error_title="Server Error",
        error_message="An unexpected server error occurred. Please try again.",
    ), 500
