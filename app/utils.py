"""
Image validation and preprocessing utilities.
"""
import base64
import io
import logging
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
MAX_DIMENSION = 4096


def allowed_file(filename: str) -> bool:
    """Return True if the file extension is in the allowed set."""
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def validate_and_open_image(file_storage) -> Image.Image:
    """
    Validate file type and open as PIL Image.

    Raises
    ------
    ValueError
        If the file type is not allowed or the image cannot be opened.
    """
    if not allowed_file(file_storage.filename):
        raise ValueError(
            f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    try:
        image = Image.open(file_storage.stream)
        image.verify()  # Check integrity
        file_storage.stream.seek(0)
        image = Image.open(file_storage.stream)
    except Exception as exc:
        raise ValueError(f"Cannot open image: {exc}") from exc

    # Sanity-check dimensions
    w, h = image.size
    if max(w, h) > MAX_DIMENSION:
        ratio = MAX_DIMENSION / max(w, h)
        image = image.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
        logger.info("Image resized to %s", image.size)

    return image


def image_to_base64(image: Image.Image, fmt: str = "JPEG") -> str:
    """Convert a PIL Image to a base64-encoded data-URI for inline display."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format=fmt, quality=85)
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64,{b64}"
