"""
One-time model download script.

Downloads the fine-tuned DINOv2 skin disease model from HuggingFace Hub
and saves it permanently to:
    checkpoints/dinov2-skin-disease/

After running this script once, the web app will always load from the
local copy — no internet required at runtime.

Usage
-----
    python download_model.py
"""
import logging
import sys
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

MODEL_REPO      = "Jayanth2002/dinov2-base-finetuned-SkinDisease"
LOCAL_MODEL_DIR = Path(__file__).resolve().parent / "checkpoints" / "dinov2-skin-disease"


def download_and_save():
    try:
        from transformers import AutoModelForImageClassification, AutoImageProcessor
    except ImportError:
        logger.error("transformers is not installed. Run: pip install transformers")
        sys.exit(1)

    if (LOCAL_MODEL_DIR / "config.json").exists():
        logger.info("Model already exists at: %s", LOCAL_MODEL_DIR)
        logger.info("Delete that directory and re-run to force re-download.")
        return

    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("=" * 60)
    logger.info("Downloading model from HuggingFace Hub…")
    logger.info("  Source : %s", MODEL_REPO)
    logger.info("  Target : %s", LOCAL_MODEL_DIR)
    logger.info("=" * 60)

    logger.info("Downloading image processor…")
    processor = AutoImageProcessor.from_pretrained(MODEL_REPO)
    processor.save_pretrained(str(LOCAL_MODEL_DIR))
    logger.info("✓ Processor saved.")

    logger.info("Downloading model weights (this may take a few minutes)…")
    model = AutoModelForImageClassification.from_pretrained(MODEL_REPO)
    model.save_pretrained(str(LOCAL_MODEL_DIR))
    logger.info("✓ Model saved.")

    logger.info("=" * 60)
    logger.info("Download complete!")
    logger.info("Model stored at: %s", LOCAL_MODEL_DIR)
    logger.info("")
    logger.info("Files saved:")
    for f in sorted(LOCAL_MODEL_DIR.iterdir()):
        size_mb = f.stat().st_size / (1024 * 1024)
        logger.info("  %-45s  %.1f MB", f.name, size_mb)
    logger.info("=" * 60)
    logger.info("You can now run the app with: python run.py")


if __name__ == "__main__":
    download_and_save()
