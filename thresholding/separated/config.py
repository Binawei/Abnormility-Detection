"""
Phase 2B Configuration: Separated Tissue Uncertainty Approach
Learns separate thresholds for muscle, endometrium, and midline uncertainties.
"""

import os
import torch

# ============================================================================
# PATHS
# ============================================================================

V9_DIR        = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ERROR_MAPS_DIR = os.path.join(V9_DIR, 'error_maps')

import platform
if platform.system() == "Windows" or os.path.exists(r"C:\Users\Binawei Gbamila\Desktop\phd\segmentations\segs"):
    ANNOTATIONS_DIR = os.path.normpath(r"C:\Users\Binawei Gbamila\Desktop\phd\segmentations\segs")
else:
    ANNOTATIONS_DIR = "/mnt/c/Users/Binawei Gbamila/Desktop/phd/segmentations/segs"

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================================
# TISSUE TYPES
# ============================================================================

TISSUES = ['muscle', 'endometrium', 'midline']

# ============================================================================
# CASES (same split as phase2_aggregated)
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
    "APU_FL3300 D6stim ADENO 22.3.21":        "APU_FL3300 D6stim ADENO 22.3.21-Segmentation.nii",
    "TL04051640D12stimAdeno":                  "TL04051640D12stimAdeno-Segmentation.nii",
    "KC41714618Day9stimAdenoexamplevideo":      "KC41714618Day9stimAdenoexamplevideo-Segmentation.nii",
    "CC21460186D10FTETSDMODAObs1i":            "CC21460186D10FTETSDMODAObs1i-Segmentation.nii",
    "CC21460186Day of ETSDMODA2":              "CC21460186Day of ETSDMODA2-Segmentation.nii",
    "CM 41060268 SDFTET":                      "CM 41060268 SDFTET-Segmentation.nii",
    "GC41173292 D11FTET":                      "GC41173292 D11FTET-Segmentation.nii",
    "JM40632979Day3stimMODAObs1ii":            "JM40632979Day3stimMODAObs1ii-Segmentation.nii"
}

# ============================================================================
# GRADIENT DESCENT SETTINGS
# ============================================================================

# One threshold per tissue + one for image error
INITIAL_PARAMS = {
    'threshold_img':    0.10,
    'threshold_muscle': 0.10,
    'threshold_endo':   0.10,
    'threshold_cavity': 0.10,
}

LEARNING_RATE = 0.01
MAX_EPOCHS    = 500
PATIENCE      = 60
MIN_DELTA     = 1e-5
STEEPNESS     = 50

# ============================================================================
# GRID SEARCH SETTINGS
# ============================================================================

GRID_SEARCH_RANGES = {
    'threshold_img':    [0.05, 0.10, 0.15, 0.20],
    'threshold_muscle': [0.05, 0.10, 0.15, 0.20],
    'threshold_endo':   [0.05, 0.10, 0.15, 0.20],
    'threshold_cavity': [0.05, 0.10, 0.15, 0.20],
}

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

def get_all_cases():
    return TRAIN_CASES + VAL_CASES

def get_annotation_path(case_name):
    seg_file = SEGMENTATION_FILES.get(case_name)
    if seg_file is None:
        raise ValueError(f"No segmentation file found for case: {case_name}")
    return os.path.normpath(os.path.join(ANNOTATIONS_DIR, seg_file))

def get_error_map_path(case_name, error_type, slice_num=0):
    filename = f"{case_name}_s{slice_num}.npy"
    return os.path.join(ERROR_MAPS_DIR, 'abnormal', error_type, filename)
