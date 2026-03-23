"""
Pytest configuration and fixtures.
"""
import io
import pytest
from PIL import Image, ImageDraw

from app import create_app


@pytest.fixture(scope="session")
def app():
    application = create_app()
    application.config["TESTING"] = True
    return application


@pytest.fixture(scope="session")
def client(app):
    return app.test_client()


@pytest.fixture
def sample_image_bytes() -> bytes:
    """Generate a minimal synthetic skin-like image (100x100 pink gradient)."""
    img = Image.new("RGB", (100, 100), color=(210, 150, 130))
    draw = ImageDraw.Draw(img)
    draw.ellipse([20, 20, 80, 80], fill=(180, 100, 90))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf.read()


@pytest.fixture
def sample_pil_image() -> Image.Image:
    """Return a synthetic PIL Image for predictor tests."""
    img = Image.new("RGB", (224, 224), color=(210, 150, 130))
    draw = ImageDraw.Draw(img)
    draw.ellipse([40, 40, 184, 184], fill=(180, 100, 90))
    return img
