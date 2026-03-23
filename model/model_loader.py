"""
Model loader — loads the locally saved DermAI skin disease model.

The model weights are stored in:
    checkpoints/skin-disease-model/

No internet connection is required. All inference runs fully offline.
"""
import logging
import threading
from pathlib import Path

import torch
from transformers import AutoModelForImageClassification, AutoImageProcessor

logger = logging.getLogger(__name__)

# ── Local model path ───────────────────────────────────────────────────────────
LOCAL_MODEL_DIR = Path(__file__).resolve().parent.parent / "checkpoints" / "dinov2-skin-disease"

# ── Singleton state ───────────────────────────────────────────────────────────
_model     = None
_processor = None
_device    = None
_lock      = threading.Lock()


def get_device() -> torch.device:
    """Return the best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model():
    """
    Load the DermAI model and image processor from local disk.

    Returns
    -------
    tuple[AutoModelForImageClassification, AutoImageProcessor, torch.device]
    """
    global _model, _processor, _device

    if _model is not None:
        return _model, _processor, _device

    with _lock:
        if _model is not None:
            return _model, _processor, _device

        _device = get_device()

        if not LOCAL_MODEL_DIR.exists() or not (LOCAL_MODEL_DIR / "config.json").exists():
            raise FileNotFoundError(
                f"Model not found at '{LOCAL_MODEL_DIR}'. "
                "Please place the model files in the checkpoints/dinov2-skin-disease/ directory."
            )

        logger.info("Loading DermAI model from: %s", LOCAL_MODEL_DIR)

        _processor = AutoImageProcessor.from_pretrained(
            str(LOCAL_MODEL_DIR),
            local_files_only=True,
        )
        _model = AutoModelForImageClassification.from_pretrained(
            str(LOCAL_MODEL_DIR),
            local_files_only=True,
        )

        _model.to(_device)
        _model.eval()
        logger.info("Model ready on device: %s", _device)

    return _model, _processor, _device


def get_model_info() -> dict:
    """Return metadata about the loaded model."""
    global _device
    if _device is None:
        _device = get_device()

    return {
        "local_path": str(LOCAL_MODEL_DIR),
        "base_architecture": "DINOv2-Base (ViT-B/14)",
        "task": "Image Classification — Skin Disease Detection",
        "num_classes": 31,
        "device": str(_device),
        "framework": "PyTorch + HuggingFace Transformers",
        "training": {
            "learning_rate": 5e-5,
            "train_batch_size": 32,
            "eval_batch_size": 32,
            "seed": 42,
            "gradient_accumulation_steps": 4,
            "total_train_batch_size": 128,
            "optimizer": "AdamW (betas=(0.9, 0.999), eps=1e-08)",
            "lr_scheduler": "linear with 10% warmup",
            "num_epochs": 10,
            "final_val_accuracy": 0.9557,
            "final_val_loss": 0.1321,
        },
    }
