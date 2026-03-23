"""
Inference pipeline — returns top-k predictions with confidence scores.
"""
from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from .model_loader import load_model
from .class_names import CLASS_NAMES, DISEASE_INFO, SEVERITY_COLORS

logger = logging.getLogger(__name__)

TOP_K = 5  # Number of top predictions to return


def predict(image: Image.Image, top_k: int = TOP_K) -> list[dict[str, Any]]:
    """
    Run inference on a PIL image and return top-k predictions.

    Parameters
    ----------
    image : PIL.Image.Image
        The input skin image (any mode; will be converted to RGB).
    top_k : int
        Number of top predictions to return (default: 5).

    Returns
    -------
    list[dict]
        Sorted list (highest confidence first) of:
        {
            "rank":        int,
            "class_name":  str,
            "confidence":  float,       # 0–100 %
            "category":    str,
            "severity":    str,
            "severity_color": str,
            "description": str,
        }
    """
    model, processor, device = load_model()

    # ── Pre-process ──────────────────────────────────────────────────────────
    image = image.convert("RGB")
    encoding = processor(images=image, return_tensors="pt")
    encoding = {k: v.to(device) for k, v in encoding.items()}

    # ── Forward pass ─────────────────────────────────────────────────────────
    with torch.no_grad():
        outputs = model(**encoding)
        logits = outputs.logits                          # (1, num_classes)
        probabilities = F.softmax(logits, dim=-1)[0]    # (num_classes,)

    # ── Top-k selection ──────────────────────────────────────────────────────
    top_k = min(top_k, len(CLASS_NAMES))
    top_probs, top_indices = torch.topk(probabilities, k=top_k)

    results: list[dict[str, Any]] = []
    for rank, (prob, idx) in enumerate(
        zip(top_probs.tolist(), top_indices.tolist()), start=1
    ):
        name = CLASS_NAMES[idx]
        info = DISEASE_INFO.get(name, {})
        severity = info.get("severity", "Unknown")

        results.append(
            {
                "rank": rank,
                "class_name": name,
                "confidence": round(prob * 100, 2),
                "category": info.get("category", "Unknown"),
                "severity": severity,
                "severity_color": SEVERITY_COLORS.get(severity, "#aaaaaa"),
                "description": info.get("description", ""),
            }
        )

    logger.info(
        "Prediction: %s (%.2f%%)", results[0]["class_name"], results[0]["confidence"]
    )
    return results


def predict_from_path(image_path: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
    """Convenience wrapper to predict directly from an image file path."""
    image = Image.open(image_path)
    return predict(image, top_k=top_k)
