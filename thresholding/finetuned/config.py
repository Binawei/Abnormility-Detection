"""
V10 Configuration: Unfrozen VAE Fine-tuning
Fine-tunes the V7 VAE on annotated cases with annotation supervision,
then learns thresholds on the resulting error maps.
"""

import os
import torch
import platform

# ============================================================================
# PATHS
# ============================================================================

V10_DIR        = os.path.dirname(os.path.abspath(__file__))
V9_DIR         = os.path.abspath(os.path.join(V10_DIR, '..', 'V9'))
CVAE_DIR       = os.path.abspath(os.path.join(V10_DIR, '..'))

# V7 pretrained checkpoint to start from
VAE_CHECKPOINT = os.path.join(CVAE_DIR, 'checkpoints', 'V7', 'best_model.pth')

# PNG images
ABNORMAL_DIR   = os.path.join(CVAE_DIR, 'png_data', 'abnormal')
NORMAL_DIR     = os.path.join(CVAE_DIR, 'png_data', 'normal')

# Segmentation uncertainty maps (already generated in V9 phase 1)
ERROR_MAPS_DIR = os.path.join(V9_DIR, 'error_maps')

# Manual annotations
if platform.system() == "Windows" or os.path.exists(r"C:\Users\Binawei Gbamila\Desktop\phd\segmentations\segs"):
    ANNOTATIONS_DIR = os.path.normpath(r"C:\Users\Binawei Gbamila\Desktop\phd\segmentations\segs")
else:
    ANNOTATIONS_DIR = "/mnt/c/Users/Binawei Gbamila/Desktop/phd/segmentations/segs"

RESULTS_DIR    = os.path.join(V10_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

FINETUNED_VAE_PATH = os.path.join(RESULTS_DIR, 'finetuned_vae.pth')

# ============================================================================
# CASES
# ============================================================================

TRAIN_CASES = [
    "APU_FL3300 D6stim ADENO 22.3.21",
    "TL04051640D12stimAdeno",
    "KC41714618Day9stimAdenoexamplevideo",
    "CC21460186D10FTETSDMODAObs1i"
]

VAL_CASES = [
    "CC21460186Day of ETSDMODA2",
    "CM 41060268 SDFTET",
    "GC41173292 D11FTET",
    "JM40632979Day3stimMODAObs1ii"
]

SEGMENTATION_FILES = {
    "APU_FL3300 D6stim ADENO 22.3.21":       "APU_FL3300 D6stim ADENO 22.3.21-Segmentation.nii",
    "TL04051640D12stimAdeno":                 "TL04051640D12stimAdeno-Segmentation.nii",
    "KC41714618Day9stimAdenoexamplevideo":     "KC41714618Day9stimAdenoexamplevideo-Segmentation.nii",
    "CC21460186D10FTETSDMODAObs1i":           "CC21460186D10FTETSDMODAObs1i-Segmentation.nii",
    "CC21460186Day of ETSDMODA2":             "CC21460186Day of ETSDMODA2-Segmentation.nii",
    "CM 41060268 SDFTET":                     "CM 41060268 SDFTET-Segmentation.nii",
    "GC41173292 D11FTET":                     "GC41173292 D11FTET-Segmentation.nii",
    "JM40632979Day3stimMODAObs1ii":           "JM40632979Day3stimMODAObs1ii-Segmentation.nii",
}

# ============================================================================
# VAE ARCHITECTURE (must match V7)
# ============================================================================

LATENT_DIM = 64

# ============================================================================
# VAE FINE-TUNING SETTINGS
# ============================================================================

# Fine-tune the VAE on annotated abnormal cases
# Loss = reconstruction_loss + beta * KL + lambda_seg * segmentation_guidance_loss
FINETUNE_LR        = 1e-5      # Small LR to avoid destroying pretrained weights
FINETUNE_EPOCHS    = 100
FINETUNE_BETA      = 0.01      # Same KL weight as V7 training
FINETUNE_LAMBDA    = 1.0       # Weight for segmentation guidance loss
FINETUNE_PATIENCE  = 20

# ============================================================================
# THRESHOLD OPTIMIZATION SETTINGS
# ============================================================================

TISSUES = ['muscle', 'endometrium', 'midline']

INITIAL_PARAMS = {
    'threshold_img':    0.10,
    'threshold_muscle': 0.10,
    'threshold_endo':   0.10,
    'threshold_midline': 0.10,
}

LEARNING_RATE = 0.01
MAX_EPOCHS    = 500
PATIENCE      = 50
MIN_DELTA     = 1e-5
STEEPNESS     = 50

# ============================================================================
# DEVICE
# ============================================================================

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# ============================================================================
# HELPERS
# ============================================================================

def get_annotation_path(case_name):
    seg_file = SEGMENTATION_FILES.get(case_name)
    if seg_file is None:
        raise ValueError(f"No segmentation file for case: {case_name}")
    return os.path.normpath(os.path.join(ANNOTATIONS_DIR, seg_file))

def get_seg_error_map_path(case_name, tissue, slice_num):
    """Get path to per-tissue seg uncertainty map (generated in V9 phase 1)."""
    filename = f"{case_name}_s{slice_num}.npy"
    return os.path.join(ERROR_MAPS_DIR, 'abnormal', f'seg_errors_{tissue}', filename)

def get_image_path(case_name, slice_num):
    filename = f"{case_name}_s{slice_num}.png"
    return os.path.join(ABNORMAL_DIR, filename)
