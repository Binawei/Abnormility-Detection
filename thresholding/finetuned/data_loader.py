"""
V10 Data Loader.
Loads images, annotations, and seg uncertainty maps for fine-tuning and threshold optimization.
"""

import os
import numpy as np
import nibabel as nib
import torch
from PIL import Image
from scipy.ndimage import zoom
import config


def load_annotation_volume(case_name, target_size=(256, 256)):
    """Load all slices from manual annotation. Returns list of (H,W) binary arrays."""
    ann_path = config.get_annotation_path(case_name)
    if not os.path.exists(ann_path):
        raise FileNotFoundError(f"Annotation not found: {ann_path}")

    nii_img = nib.load(ann_path)
    data    = nii_img.get_fdata()
    if data.ndim > 3:
        data = data[:, :, :, 0]
    if data.ndim == 2:
        data = data[:, :, np.newaxis]

    slices = []
    for s in range(data.shape[2]):
        sl = (data[:, :, s].squeeze() > 0.5).astype(np.float32)
        if sl.shape != target_size:
            zf = (target_size[0] / sl.shape[0], target_size[1] / sl.shape[1])
            sl = zoom(sl, zf, order=0)
        sl = np.ascontiguousarray(np.fliplr(np.rot90(sl, k=1)))
        slices.append(sl)
    return slices


def load_image(case_name, slice_num):
    """Load PNG image as normalised (256,256) float32 array."""
    path = config.get_image_path(case_name, slice_num)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    img = np.array(Image.open(path).convert('L').resize((256, 256))).astype(np.float32) / 255.0
    return img


def load_seg_maps(case_name, slice_num):
    """Load per-tissue seg uncertainty maps. Returns dict of (H,W) arrays."""
    tissue_maps = {}
    for tissue in config.TISSUES:
        path = config.get_seg_error_map_path(case_name, tissue, slice_num)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Seg map not found: {path}")
        tissue_maps[tissue] = np.ascontiguousarray(
            np.fliplr(np.rot90(np.load(path).astype(np.float32), k=1))
        )
    return tissue_maps


def prepare_data(cases, label=""):
    """Load all slices for a list of cases."""
    print(f"\nLoading {len(cases)} {label} cases...")
    data = []

    for case_name in cases:
        try:
            annotation_slices = load_annotation_volume(case_name)
            print(f"\n  {case_name}: {len(annotation_slices)} slices")

            for slice_idx in range(len(annotation_slices)):
                try:
                    image      = load_image(case_name, slice_idx)
                    seg_maps   = load_seg_maps(case_name, slice_idx)
                    annotation = annotation_slices[slice_idx]

                    data.append({
                        'case_name':   f"{case_name}_s{slice_idx}",
                        'slice_num':   slice_idx,
                        'image':       image,
                        'annotation':  annotation,
                        'muscle':      seg_maps['muscle'],
                        'endometrium': seg_maps['endometrium'],
                        'midline':      seg_maps['midline'],
                    })
                    print(f"    ✓ Slice {slice_idx}: {annotation.sum():.0f} annotated pixels")

                except FileNotFoundError as e:
                    print(f"    ✗ Slice {slice_idx}: {e}")
                    continue

        except Exception as e:
            print(f"  ✗ Failed to load {case_name}: {e}")
            continue

    print(f"\n✓ Loaded {len(data)} slices total")
    return data


def prepare_training_data():
    return prepare_data(config.TRAIN_CASES, label="training")


def prepare_validation_data():
    return prepare_data(config.VAL_CASES, label="validation")


def to_tensor(d):
    """Convert numpy arrays to PyTorch tensors."""
    return {
        'case_name':   d['case_name'],
        'slice_num':   d['slice_num'],
        'image':       torch.from_numpy(d['image']).unsqueeze(0).to(config.DEVICE),  # (1,H,W)
        'annotation':  torch.from_numpy(d['annotation']).to(config.DEVICE),
        'muscle':      torch.from_numpy(d['muscle']).to(config.DEVICE),
        'endometrium': torch.from_numpy(d['endometrium']).to(config.DEVICE),
        'midline':      torch.from_numpy(d['midline']).to(config.DEVICE),
    }


def compute_bounds(data_list):
    """Compute min/max bounds for threshold clamping."""
    keys = ['img_error', 'muscle', 'endometrium', 'midline']
    bounds = {}
    for k in keys:
        map_key = k if k != 'img_error' else None
        if map_key is None:
            # img_error computed after fine-tuning; use [0, 0.5] as safe default
            bounds[k] = (0.0, 0.5)
            continue
        vals = []
        for d in data_list:
            v = d[map_key]
            if hasattr(v, 'cpu'):
                v = v.cpu().numpy()
            vals.append(v)
        bounds[k] = (float(min(v.min() for v in vals)), float(max(v.max() for v in vals)))
        print(f"  {k}: [{bounds[k][0]:.4f}, {bounds[k][1]:.4f}]")
    return bounds
