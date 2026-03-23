# DermAI — Skin Disease Detection

A production-ready AI-powered web application that classifies **31 dermatological conditions** from skin images using a fine-tuned DINOv2 Vision Transformer. Achieves **95.57% validation accuracy** and runs fully offline after the initial model setup.

---

## Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Project Structure](#project-structure)
4. [Architecture](#architecture)
5. [Disease Classes](#disease-classes)
6. [Training](#training)
7. [Setup & Installation](#setup--installation)
8. [Running the Application](#running-the-application)
9. [Web Interface](#web-interface)
10. [REST API](#rest-api)
11. [Running Tests](#running-tests)
12. [Re-training the Model](#re-training-the-model)
13. [Evaluation](#evaluation)
14. [Configuration Reference](#configuration-reference)
15. [Medical Disclaimer](#medical-disclaimer)

---

## Overview

DermAI is an end-to-end skin disease detection system built around a fine-tuned **DINOv2-Base** Vision Transformer. The model was trained on a multi-class dermatology dataset spanning 31 conditions across malignant, benign, bacterial, viral, fungal, parasitic, autoimmune, genetic, and inflammatory categories.

The system exposes both a **web interface** for interactive diagnosis and a **JSON REST API** for programmatic access. All model weights are stored locally — no internet connection is required at runtime.

---

## Features

- Classifies 31 distinct skin conditions with top-K ranked predictions
- Confidence scores with color-coded severity indicators
- Drag-and-drop image upload with client-side preview
- Selectable top-K output (1 – 10 predictions)
- REST API endpoint returning structured JSON
- Fully offline — model loaded from local disk on startup
- Thread-safe singleton model loader (ready before first request)
- Supports JPEG, PNG, BMP, WEBP, and TIFF input formats
- Auto-resizes oversized images (>4096px) before inference
- 21-test pytest suite covering unit and integration tests

---

## Project Structure

```
Skin_Disease_Detection/
│
├── app/                        # Flask web application
│   ├── __init__.py             # App factory; pre-loads model at startup
│   ├── routes.py               # URL routes and error handlers
│   └── utils.py                # Image validation and base64 encoding
│
├── model/                      # Model core
│   ├── __init__.py
│   ├── class_names.py          # 31 class labels + descriptions + severity
│   ├── model_loader.py         # Thread-safe singleton loader (local only)
│   └── predictor.py            # Inference pipeline; returns top-K results
│
├── training/                   # Training pipeline
│   ├── __init__.py
│   ├── config.py               # All hyperparameters and training history
│   ├── dataset.py              # SkinDiseaseDataset + DataLoader builder
│   ├── train.py                # Fine-tuning script with AMP
│   └── evaluate.py             # Accuracy, classification report, confusion matrix
│
├── templates/                  # Jinja2 HTML templates
│   ├── base.html               # Base layout (navbar, footer)
│   ├── index.html              # Upload page with drag-and-drop
│   ├── result.html             # Prediction results with confidence bars
│   ├── about.html              # Model info, training history, disease classes
│   └── error.html              # Generic error display
│
├── static/
│   ├── css/style.css           # Dark glassmorphism theme
│   └── js/main.js              # Drag-drop, preview, form animation
│
├── tests/
│   ├── conftest.py             # Session-scoped fixtures + synthetic images
│   ├── test_predictor.py       # 9 unit tests for inference pipeline
│   └── test_routes.py          # 12 integration tests for Flask routes
│
├── checkpoints/
│   └── dinov2-skin-disease/    # Saved model weights (local, offline)
│       ├── config.json
│       ├── model.safetensors
│       └── preprocessor_config.json
│
├── run.py                      # Application entry point
└── requirements.txt            # Python dependencies (pinned)
```

---

## Architecture

### Model Architecture

The system uses a **DINOv2-Base** Vision Transformer backbone fine-tuned for multi-class image classification:

```
Input Image (224 × 224 px)
        ↓
Patch Embedding  (196 patches of 14 × 14 px)
        ↓
DINOv2 Transformer Encoder
  • 12 Transformer layers
  • 768-dimensional hidden states
  • 12 attention heads
  • 86M total parameters
        ↓
[CLS] Token Representation (768-dim)
        ↓
Linear Classifier Head  (768 → 31)
        ↓
Softmax  →  Top-K Predictions
```

### Inference Pipeline

1. Image is uploaded via browser or API
2. `validate_and_open_image()` checks file type, verifies integrity, resizes if >4096px
3. `predict()` converts to RGB, passes through `AutoImageProcessor` (resize + normalize to 224×224)
4. Forward pass through the model with `torch.no_grad()`
5. Softmax probabilities → top-K selection
6. Each result is enriched with category, severity, color, and description from `DISEASE_INFO`

### Model Loading Strategy

- Model files reside in `checkpoints/dinov2-skin-disease/`
- Loaded **once** at application startup via a thread-safe double-checked singleton
- `local_files_only=True` ensures zero network calls at runtime
- Automatic device selection: CUDA → MPS → CPU

---

## Disease Classes

The model classifies 31 dermatological conditions across 11 categories:

| # | Disease | Category | Severity |
|---|---------|----------|----------|
| 1 | Basal Cell Carcinoma | Malignant | High |
| 2 | Melanoma | Malignant | **Critical** |
| 3 | Mycosis Fungoides | Malignant | High |
| 4 | Squamous Cell Carcinoma | Malignant | High |
| 5 | Actinic Keratosis | Premalignant | Medium |
| 6 | Nevus | Benign | Low |
| 7 | Dermatofibroma | Benign | Low |
| 8 | Pigmented Benign Keratosis | Benign | Low |
| 9 | Seborrheic Keratosis | Benign | Low |
| 10 | Psoriasis | Autoimmune | Medium |
| 11 | Lupus Erythematosus Chronicus Discoides | Autoimmune | Medium |
| 12 | Herpes Simplex | Viral | Low |
| 13 | Molluscum Contagiosum | Viral | Low |
| 14 | Impetigo | Bacterial | Low |
| 15 | Leprosy Borderline | Bacterial | Medium |
| 16 | Leprosy Lepromatous | Bacterial | High |
| 17 | Leprosy Tuberculoid | Bacterial | Medium |
| 18 | Larva Migrans | Parasitic | Low |
| 19 | Pediculosis Capitis | Parasitic | Low |
| 20 | Tungiasis | Parasitic | Medium |
| 21 | Tinea Corporis | Fungal | Low |
| 22 | Tinea Nigra | Fungal | Low |
| 23 | Darier's Disease | Genetic | Medium |
| 24 | Epidermolysis Bullosa Pruriginosa | Genetic | High |
| 25 | Hailey-Hailey Disease | Genetic | Medium |
| 26 | Neurofibromatosis | Genetic | Medium |
| 27 | Lichen Planus | Inflammatory | Medium |
| 28 | Pityriasis Rosea | Inflammatory | Low |
| 29 | Papilomatosis Confluentes And Reticulate | Dermatological | Low |
| 30 | Porokeratosis Actinic | Dermatological | Medium |
| 31 | Vascular Lesion | Vascular | Low |

**Severity color coding:**

| Level | Color | Hex |
|-------|-------|-----|
| Critical | Red | `#ff2d55` |
| High | Orange | `#ff6b35` |
| Medium | Tan | `#f7c59f` |
| Low | Green | `#4cd964` |

---

## Training

### Dataset Format

Organize your images into subdirectories named exactly after each class:

```
data/
├── Melanoma/
│   ├── img_001.jpg
│   └── img_002.jpg
├── Psoriasis/
│   └── img_001.jpg
└── ...     (one folder per class, folder names must match CLASS_NAMES exactly)
```

The dataset is split **80% train / 10% val / 10% test** using a reproducible seed (42).

### Data Augmentation

| Split | Transforms Applied |
|-------|--------------------|
| Train | RandomResizedCrop (scale 0.7–1.0), RandomHorizontalFlip (p=0.5), RandomVerticalFlip (p=0.2), RandomRotation (±20°), ColorJitter (brightness/contrast/saturation/hue), RandomGrayscale (p=0.05), Normalize |
| Val / Test | Resize to 256px → CenterCrop to 224px, Normalize |

Normalization uses ImageNet statistics: mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning Rate | 5e-5 |
| Weight Decay | 0.01 |
| Adam β₁ | 0.9 |
| Adam β₂ | 0.999 |
| Adam ε | 1e-8 |
| Batch Size (per step) | 32 |
| Gradient Accumulation Steps | 4 |
| Effective Batch Size | 128 |
| LR Scheduler | Linear with 10% warmup |
| Epochs | 10 |
| Gradient Clipping | max norm 1.0 |
| Mixed Precision | AMP (CUDA only) |
| Seed | 42 |

### Training Results

| Epoch | Step | Train Loss | Val Loss | Val Accuracy |
|-------|------|------------|----------|:------------:|
| 1 | 282 | 0.9599 | 0.6866 | 78.11% |
| 2 | 565 | 0.6176 | 0.4806 | 83.99% |
| 3 | 847 | 0.4614 | 0.3092 | 89.34% |
| 4 | 1130 | 0.3976 | 0.2620 | 91.41% |
| 5 | 1412 | 0.3606 | 0.2514 | 92.08% |
| 6 | 1695 | 0.3075 | 0.1968 | 93.20% |
| 7 | 1977 | 0.2152 | 0.2004 | 93.77% |
| 8 | 2260 | 0.2194 | 0.1627 | 94.42% |
| 9 | 2542 | 0.1706 | 0.1449 | 95.00% |
| **9.98** | **2820** | **0.1720** | **0.1321** | **95.57%** |

Best model saved at epoch 9.98 with **val loss 0.1321** and **val accuracy 95.57%**.

---

## Setup & Installation

### Prerequisites

- Python 3.10 or higher
- pip

### Steps

**1. Navigate to the project directory**

```bash
cd Skin_Disease_Detection
```

**2. Create and activate a virtual environment**

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Confirm model files are in place**

The following files must exist before starting the app:

```
checkpoints/dinov2-skin-disease/
├── config.json
├── model.safetensors
└── preprocessor_config.json
```

If any file is missing, place the model artifacts in that directory before proceeding.

---

## Running the Application

```bash
# Activate the virtual environment first
python run.py
```

The server binds to `0.0.0.0:5000`. Open your browser at:

```
http://127.0.0.1:5000
```

On startup the model is loaded from disk into memory — all subsequent predictions are served without disk I/O.

**Production deployment with Gunicorn:**

```bash
pip install gunicorn
gunicorn -w 1 -b 0.0.0.0:5000 run:app
```

> Use a single worker (`-w 1`) so the model is only loaded once.

---

## Web Interface

### Pages

| URL | Method | Description |
|-----|--------|-------------|
| `/` | GET | Upload page — drag-and-drop or file browser |
| `/predict` | POST | Runs inference; returns results page |
| `/about` | GET | Model architecture, training history, class list |

### How to Use

1. Open `http://127.0.0.1:5000`
2. Drag a skin image onto the upload area, or click **Browse** to select a file
3. Choose how many predictions to display (3 / 5 / 7 / 10)
4. Click **Analyze Image**
5. The results page shows ranked predictions with confidence percentages and severity badges

### Accepted Image Formats

`.jpg` · `.jpeg` · `.png` · `.bmp` · `.webp` · `.tiff`

Maximum upload size: **16 MB**. Images larger than 4096px on any side are automatically downscaled using Lanczos resampling before inference.

---

## REST API

### `POST /api/predict`

Accepts a multipart/form-data upload and returns ranked predictions as JSON.

**Request**

```bash
curl -X POST "http://127.0.0.1:5000/api/predict?top_k=5" \
  -F "file=@/path/to/skin_image.jpg"
```

**Query Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `top_k` | integer | 5 | Number of top predictions to return |

**Success Response — `200 OK`**

```json
{
  "status": "success",
  "predictions": [
    {
      "rank": 1,
      "class_name": "Melanoma",
      "confidence": 87.43,
      "category": "Malignant",
      "severity": "Critical",
      "severity_color": "#ff2d55",
      "description": "Dangerous form of skin cancer developing from melanocytes."
    },
    {
      "rank": 2,
      "class_name": "Basal Cell Carcinoma",
      "confidence": 7.21,
      "category": "Malignant",
      "severity": "High",
      "severity_color": "#ff6b35",
      "description": "Most common form of skin cancer arising from basal cells."
    }
  ]
}
```

**Error Responses**

| HTTP Code | Reason |
|-----------|--------|
| `400` | No file provided, unsupported file format, or corrupt/unreadable image |
| `500` | Internal inference failure |

---

## Running Tests

```bash
# From the project root with venv active
pytest tests/ -v
```

**Test coverage summary:**

| Test File | Count | Covers |
|-----------|-------|--------|
| `tests/test_predictor.py` | 9 | Return type, top-K length, result dict keys, valid class names, confidence range (0–100%), confidence sum (~100%), descending order, rank starts at 1, RGBA→RGB conversion |
| `tests/test_routes.py` | 12 | `GET /` returns 200, upload form present, brand name present, `GET /about` returns 200 with training stats, `POST /predict` with no file (400), empty filename (400), invalid type (400), valid JPEG (200), confidence in results, `POST /api/predict` no file (400 + JSON error), valid image (200 + 5 predictions), `GET /nonexistent` (404) |

**Run a single test module:**

```bash
pytest tests/test_predictor.py -v
pytest tests/test_routes.py -v
```

---

## Re-training the Model

To fine-tune on your own dataset:

**1. Prepare the dataset** in the format described in [Dataset Format](#dataset-format).

**2. Launch training:**

```bash
python -m training.train --data-dir ./data
```

The script saves the best checkpoint (highest validation accuracy) to `checkpoints/best_model/`.

**3. Replace the serving model:**

```bash
# Windows
xcopy /E /Y checkpoints\best_model\* checkpoints\dinov2-skin-disease\

# macOS / Linux
cp -r checkpoints/best_model/* checkpoints/dinov2-skin-disease/
```

Restart the application to pick up the new weights.

**Training script arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--data-dir` | `data/` | Root directory of the labelled image dataset |

All hyperparameters are editable in [`training/config.py`](training/config.py).

---

## Evaluation

Generate a full evaluation report (accuracy + per-class precision/recall/F1 + confusion matrix):

```bash
python -m training.evaluate \
  --model-dir checkpoints/dinov2-skin-disease \
  --data-dir  data/ \
  --split     test
```

**Arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--model-dir` | `checkpoints/best_model` | Path to the saved model directory |
| `--data-dir` | `data/` | Root dataset directory |
| `--split` | `test` | Which split to evaluate (`train`, `val`, or `test`) |

Output is printed to stdout and includes:
- Overall accuracy
- Per-class precision, recall, and F1-score
- 31×31 confusion matrix

---

## Configuration Reference

### `training/config.py`

| Variable | Value | Description |
|----------|-------|-------------|
| `NUM_CLASSES` | 31 | Total output classes |
| `DATASET_DIR` | `data/` | Root of training images |
| `TRAIN_SPLIT` | 0.8 | Training set fraction |
| `VAL_SPLIT` | 0.1 | Validation set fraction |
| `IMAGE_SIZE` | 224 | Input image resolution (px) |
| `SEED` | 42 | Global reproducibility seed |
| `NUM_EPOCHS` | 10 | Number of training epochs |
| `TRAIN_BATCH_SIZE` | 32 | Per-step batch size |
| `GRADIENT_ACCUMULATION_STEPS` | 4 | Effective batch = 128 |
| `LEARNING_RATE` | 5e-5 | Peak AdamW learning rate |
| `WEIGHT_DECAY` | 0.01 | L2 regularization |
| `LR_SCHEDULER_TYPE` | linear | Warmup then linear decay |
| `LR_SCHEDULER_WARMUP_RATIO` | 0.1 | 10% of total steps for warmup |
| `CHECKPOINT_DIR` | `checkpoints/` | Directory for saving best model |
| `LOGGING_STEPS` | 50 | Log every N global steps |

### `app/__init__.py` — Flask Config

| Key | Value | Description |
|-----|-------|-------------|
| `MAX_CONTENT_LENGTH` | 16 MB | Maximum allowed upload size |

### `app/utils.py` — Upload Validation

| Constant | Value | Description |
|----------|-------|-------------|
| `ALLOWED_EXTENSIONS` | jpg, jpeg, png, bmp, webp, tiff | Accepted file extensions |
| `MAX_DIMENSION` | 4096 | Max side length before auto-resize |

---

## Medical Disclaimer

> **DermAI is intended for educational and research purposes only.**
>
> This application is not a certified medical device and must not be used as a substitute for professional medical diagnosis, advice, or treatment. Predictions made by this system may be incorrect. Always consult a qualified dermatologist or licensed healthcare provider for any skin condition or health concern.
