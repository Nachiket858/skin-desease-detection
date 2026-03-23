"""
Training configuration — mirrors the hyperparameters used during fine-tuning
of DINOv2-Base on the skin disease dataset.
"""

# ── Model ────────────────────────────────────────────────────────────────────
MODEL_NAME = "facebook/dinov2-base"
PRETRAINED_REPO = "Jayanth2002/dinov2-base-finetuned-SkinDisease"

# Local path where the model is stored after first download
import os as _os
LOCAL_MODEL_DIR = _os.path.join(
    _os.path.dirname(_os.path.dirname(__file__)), "checkpoints", "dinov2-skin-disease"
)

NUM_CLASSES = 31

# ── Dataset ──────────────────────────────────────────────────────────────────
DATASET_DIR = "data/"           # Root directory of your image dataset
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1
IMAGE_SIZE = 224

# ── Training hyperparameters ─────────────────────────────────────────────────
SEED = 42
NUM_EPOCHS = 10
TRAIN_BATCH_SIZE = 32
EVAL_BATCH_SIZE = 32
GRADIENT_ACCUMULATION_STEPS = 4          # Effective batch size = 128
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01

# ── Optimizer ────────────────────────────────────────────────────────────────
OPTIMIZER = "adamw"
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPSILON = 1e-8

# ── LR Scheduler ─────────────────────────────────────────────────────────────
LR_SCHEDULER_TYPE = "linear"
LR_SCHEDULER_WARMUP_RATIO = 0.1         # 10 % of total steps

# ── Checkpoint ──────────────────────────────────────────────────────────────
CHECKPOINT_DIR = "checkpoints/"
SAVE_BEST_ONLY = True
METRIC_FOR_BEST = "eval_accuracy"

# ── Logging ──────────────────────────────────────────────────────────────────
LOGGING_STEPS = 50
EVAL_STRATEGY = "epoch"

# ── Framework versions (frozen for reproducibility) ──────────────────────────
FRAMEWORK_VERSIONS = {
    "transformers": "4.33.2",
    "pytorch": "2.0.0",
    "datasets": "2.1.0",
    "tokenizers": "0.13.3",
}

# ── Training results (from our fine-tuning run) ──────────────────────────────
TRAINING_RESULTS = [
    {"epoch": 1,    "step": 282,  "train_loss": 0.9599, "val_loss": 0.6866, "val_accuracy": 0.7811},
    {"epoch": 2,    "step": 565,  "train_loss": 0.6176, "val_loss": 0.4806, "val_accuracy": 0.8399},
    {"epoch": 3,    "step": 847,  "train_loss": 0.4614, "val_loss": 0.3092, "val_accuracy": 0.8934},
    {"epoch": 4,    "step": 1130, "train_loss": 0.3976, "val_loss": 0.2620, "val_accuracy": 0.9141},
    {"epoch": 5,    "step": 1412, "train_loss": 0.3606, "val_loss": 0.2514, "val_accuracy": 0.9208},
    {"epoch": 6,    "step": 1695, "train_loss": 0.3075, "val_loss": 0.1968, "val_accuracy": 0.9320},
    {"epoch": 7,    "step": 1977, "train_loss": 0.2152, "val_loss": 0.2004, "val_accuracy": 0.9377},
    {"epoch": 8,    "step": 2260, "train_loss": 0.2194, "val_loss": 0.1627, "val_accuracy": 0.9442},
    {"epoch": 9,    "step": 2542, "train_loss": 0.1706, "val_loss": 0.1449, "val_accuracy": 0.9500},
    {"epoch": 9.98, "step": 2820, "train_loss": 0.1720, "val_loss": 0.1321, "val_accuracy": 0.9557},
]
