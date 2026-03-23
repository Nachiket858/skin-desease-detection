"""
Evaluation script — generates accuracy, classification report, and confusion matrix.
"""
import argparse
import logging
from pathlib import Path

import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForImageClassification, AutoImageProcessor

from .dataset import SkinDiseaseDataset, get_val_transforms
from .config import EVAL_BATCH_SIZE, CHECKPOINT_DIR, PRETRAINED_REPO
from model.class_names import CLASS_NAMES

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def evaluate_model(model_dir: str, data_dir: str, split: str = "test"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Evaluating on device: %s", device)

    # ── Load model ────────────────────────────────────────────────────────────
    logger.info("Loading model from: %s", model_dir)
    processor = AutoImageProcessor.from_pretrained(model_dir)
    model = AutoModelForImageClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = SkinDiseaseDataset(
        root=str(Path(data_dir) / split),
        transform=get_val_transforms(),
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=4
    )

    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(pixel_values=images)
            preds = outputs.logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ── Metrics ───────────────────────────────────────────────────────────────
    accuracy = (all_preds == all_labels).mean()
    logger.info("Test Accuracy: %.4f (%.2f%%)", accuracy, accuracy * 100)

    report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES)
    logger.info("\n%s", report)

    cm = confusion_matrix(all_labels, all_preds)
    logger.info("Confusion matrix shape: %s", cm.shape)

    return {
        "accuracy": float(accuracy),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate skin disease model")
    parser.add_argument("--model-dir", type=str,
                        default=str(Path(CHECKPOINT_DIR) / "best_model"),
                        help="Path to saved model directory")
    parser.add_argument("--data-dir", type=str, default="data/",
                        help="Root directory of the dataset")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "val", "test"])
    args = parser.parse_args()

    evaluate_model(args.model_dir, args.data_dir, args.split)
