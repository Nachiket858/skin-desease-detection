"""Model package for Skin Disease Detection."""
from .predictor import predict
from .model_loader import load_model, get_model_info

__all__ = ["predict", "load_model", "get_model_info"]
