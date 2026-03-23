"""
Custom PyTorch Dataset for skin disease image classification.
"""
import os
from pathlib import Path
from typing import Callable, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from .config import IMAGE_SIZE, TRAIN_SPLIT, VAL_SPLIT, SEED
from model.class_names import CLASS_NAMES

# ── Augmentation pipelines ────────────────────────────────────────────────────

def get_train_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Strong augmentation for training."""
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Deterministic transforms for validation / testing."""
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ── Dataset class ─────────────────────────────────────────────────────────────

class SkinDiseaseDataset(Dataset):
    """
    Dataset expects the following folder structure:
        root/
            <class_name>/
                img_001.jpg
                img_002.jpg
                ...
    """

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        class_names: Optional[list] = None,
    ):
        self.root = Path(root)
        self.transform = transform
        self.class_names = class_names or CLASS_NAMES
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.class_names)}

        self.samples: list[tuple[Path, int]] = []
        self._load_samples()

    def _load_samples(self):
        for class_dir in sorted(self.root.iterdir()):
            if not class_dir.is_dir():
                continue
            label = self.class_to_idx.get(class_dir.name)
            if label is None:
                continue
            for img_path in class_dir.glob("*.[jpJP][pnPN]*[gG]"):
                self.samples.append((img_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


def build_dataloaders(
    data_dir: str,
    train_batch_size: int = 32,
    eval_batch_size: int = 32,
    num_workers: int = 4,
    seed: int = SEED,
) -> dict[str, DataLoader]:
    """
    Build train / val / test DataLoaders from a directory.
    Uses a reproducible random split.
    """
    full_dataset = SkinDiseaseDataset(data_dir, transform=get_train_transforms())

    total = len(full_dataset)
    n_train = int(total * TRAIN_SPLIT)
    n_val   = int(total * VAL_SPLIT)
    n_test  = total - n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = torch.utils.data.random_split(
        full_dataset, [n_train, n_val, n_test], generator=generator
    )

    # Override transforms for val / test (no augmentation)
    val_ds.dataset  = SkinDiseaseDataset(data_dir, transform=get_val_transforms())
    test_ds.dataset = SkinDiseaseDataset(data_dir, transform=get_val_transforms())

    return {
        "train": DataLoader(train_ds, batch_size=train_batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=True),
        "val":   DataLoader(val_ds,   batch_size=eval_batch_size,  shuffle=False,
                            num_workers=num_workers, pin_memory=True),
        "test":  DataLoader(test_ds,  batch_size=eval_batch_size,  shuffle=False,
                            num_workers=num_workers, pin_memory=True),
    }
