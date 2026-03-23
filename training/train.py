"""
Training script for fine-tuning DINOv2-Base on the Skin Disease dataset.

Usage
-----
    python -m training.train --data-dir ./data --epochs 10

Training results (our run):
    Epoch  | Step | Train Loss | Val Loss | Val Accuracy
    -------|------|------------|----------|-------------
        1  |  282 |    0.9599  |   0.6866 |       78.11%
        2  |  565 |    0.6176  |   0.4806 |       83.99%
        3  |  847 |    0.4614  |   0.3092 |       89.34%
        4  | 1130 |    0.3976  |   0.2620 |       91.41%
        5  | 1412 |    0.3606  |   0.2514 |       92.08%
        6  | 1695 |    0.3075  |   0.1968 |       93.20%
        7  | 1977 |    0.2152  |   0.2004 |       93.77%
        8  | 2260 |    0.2194  |   0.1627 |       94.42%
        9  | 2542 |    0.1706  |   0.1449 |       95.00%
     9.98  | 2820 |    0.1720  |   0.1321 |       95.57%

Framework versions:
    Transformers : 4.33.2
    PyTorch      : 2.0.0
    Datasets     : 2.1.0
    Tokenizers   : 0.13.3
"""

import argparse
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, SequentialLR, ConstantLR
from transformers import AutoModelForImageClassification, AutoImageProcessor

from .config import (
    MODEL_NAME,
    NUM_CLASSES,
    NUM_EPOCHS,
    TRAIN_BATCH_SIZE,
    EVAL_BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    ADAM_BETA1,
    ADAM_BETA2,
    ADAM_EPSILON,
    GRADIENT_ACCUMULATION_STEPS,
    LR_SCHEDULER_WARMUP_RATIO,
    CHECKPOINT_DIR,
    LOGGING_STEPS,
    SEED,
)
from .dataset import build_dataloaders
from model.class_names import CLASS_NAMES

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(num_classes: int = NUM_CLASSES):
    """Load pre-trained DINOv2 backbone, replace the classifier head."""
    logger.info("Loading backbone: %s", MODEL_NAME)
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_classes,
        id2label={i: name for i, name in enumerate(CLASS_NAMES)},
        label2id={name: i for i, name in enumerate(CLASS_NAMES)},
        ignore_mismatched_sizes=True,
    )
    return model


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device,
                    grad_accum_steps, epoch, global_step):
    model.train()
    running_loss = 0.0
    optimizer.zero_grad()

    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            outputs = model(pixel_values=images, labels=labels)
            loss = outputs.loss / grad_accum_steps

        scaler.scale(loss).backward()
        running_loss += loss.item() * grad_accum_steps

        if (step + 1) % grad_accum_steps == 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

        if global_step % LOGGING_STEPS == 0:
            logger.info(
                "Epoch %d | Step %d | Loss %.4f",
                epoch, global_step, running_loss / (step + 1),
            )

    avg_loss = running_loss / len(loader)
    return avg_loss, global_step


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(pixel_values=images, labels=labels)
        total_loss += outputs.loss.item()
        preds = outputs.logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


def main(args):
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on device: %s", device)

    # ── Data ──────────────────────────────────────────────────────────────────
    dataloaders = build_dataloaders(
        args.data_dir,
        train_batch_size=TRAIN_BATCH_SIZE,
        eval_batch_size=EVAL_BATCH_SIZE,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(NUM_CLASSES)
    model.to(device)

    # ── Optimiser ─────────────────────────────────────────────────────────────
    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(ADAM_BETA1, ADAM_BETA2),
        eps=ADAM_EPSILON,
    )

    total_steps = len(dataloaders["train"]) // GRADIENT_ACCUMULATION_STEPS * NUM_EPOCHS
    warmup_steps = int(total_steps * LR_SCHEDULER_WARMUP_RATIO)

    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0,
                                 total_iters=warmup_steps)
    decay_scheduler  = LinearLR(optimizer, start_factor=1.0,  end_factor=0.0,
                                 total_iters=total_steps - warmup_steps)
    scheduler = SequentialLR(optimizer,
                              schedulers=[warmup_scheduler, decay_scheduler],
                              milestones=[warmup_steps])

    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    # ── Training loop ─────────────────────────────────────────────────────────
    best_acc = 0.0
    global_step = 0
    ckpt_dir = Path(CHECKPOINT_DIR)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, global_step = train_one_epoch(
            model, dataloaders["train"], optimizer, scheduler, scaler,
            device, GRADIENT_ACCUMULATION_STEPS, epoch, global_step,
        )
        val_loss, val_acc = evaluate(model, dataloaders["val"], device)

        logger.info(
            "Epoch %02d/%02d | Train Loss %.4f | Val Loss %.4f | Val Acc %.4f",
            epoch, NUM_EPOCHS, train_loss, val_loss, val_acc,
        )

        if val_acc > best_acc:
            best_acc = val_acc
            ckpt_path = ckpt_dir / "best_model"
            model.save_pretrained(ckpt_path)
            logger.info("✓ New best model saved (val_acc=%.4f)", best_acc)

    logger.info("Training complete. Best val accuracy: %.4f", best_acc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune DINOv2 on Skin Disease dataset")
    parser.add_argument("--data-dir", type=str, default="data/",
                        help="Root directory of the skin disease dataset")
    args = parser.parse_args()
    main(args)
