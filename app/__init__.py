"""
Flask application factory.
"""
import logging
import sys
from flask import Flask

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
    stream=sys.stdout,
)

logger = logging.getLogger(__name__)


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder="../templates",
        static_folder="../static",
    )
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload
    app.config["SECRET_KEY"] = "dinov2-skin-disease-detection-2024"

    # Pre-load model at startup (warm up)
    logger.info("Pre-loading DINOv2 model at startup…")
    from model.model_loader import load_model
    try:
        load_model()
        logger.info("Model loaded successfully.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Model pre-load failed: %s (will retry on first request)", exc)

    # Register blueprints
    from .routes import main_bp
    app.register_blueprint(main_bp)

    return app
