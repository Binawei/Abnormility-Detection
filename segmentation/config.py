import os
import random

import numpy as np
import torch

# ============================================================================
# CUSTOMIZE FOR YOUR ANATOMY - EDIT THESE SETTINGS
# ============================================================================

# Number of tissue classes to segment (excluding background)
# Example: For uterus → 3 classes (Muscle, Endometrium, Midline)
# Change this based on your anatomical region
NUM_CLASSES = 3

# Names of the tissue classes you want to segment
# IMPORTANT: Update these for your specific anatomy
# Current example: Uterus anatomy
CLASS_NAMES = ["Muscle", "Endometrium", "Midline"]

# Mode: "multiclass" or "multibinary"
# - "multiclass": Single output with softmax (mutually exclusive classes)
# - "multibinary": Multiple binary outputs with sigmoid (overlapping classes possible)
MODE = "multibinary"

# Binary class names (same as CLASS_NAMES for multibinary mode)
BINARY_CLASS_NAMES = ["Muscle", "Endometrium", "Midline"]

# Class weights for handling class imbalance during training
# Adjust these based on your class frequencies
# Higher weight = more emphasis on that class
# Example: [2.0, 10.0, 15.0] means Midline gets 7.5x more weight than Muscle
BINARY_CLASS_WEIGHTS = [2.0, 10.0, 15.0]

# Per-class probability thresholds for binary predictions
# Lower threshold = more liberal (predict class more often)
# Higher threshold = more conservative (predict class less often)
THRESHOLDS = [0.5, 0.4, 0.3]

# ============================================================================
# GENERAL SETTINGS (usually don't need to change)
# ============================================================================

SEED = 42
IMG_SIZE = 256

# Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "png_data", "images")
MASK_DIR = os.path.join(BASE_DIR, "png_data", "masks")
PLOTS_DIR = "plots"
RESULTS_DIR = "results"
MODELS_DIR = "models"

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Training hyperparameters
BATCH_SIZE = 4
EPOCHS = 300
LR = 1e-4
WEIGHT_DECAY = 1e-3
DROPOUT = 0.5
EARLY_STOPPING_PATIENCE = 25

# Data split (train, validation, test)
SPLIT = (0.7, 0.15, 0.15)

# Class weights for multiclass mode (including background)
# Format: [background_weight, class1_weight, class2_weight, ...]
# Note: First weight (0.5) is for background class
CLASS_WEIGHTS = [0.5, 2.0, 10.0, 20.0]

# ============================================================================

# Device
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


def setup_reproducibility():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
