"""
Data loader for Phase 2B.
Loads manual annotations, image error maps, and per-tissue seg uncertainty maps.
"""

import os
import numpy as np
import nibabel as nib
import torch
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


def load_error_maps(case_name, slice_num=0):
    """
    Load image error and per-tissue seg uncertainty maps for one slice.

    Returns:
        img_err:    (H, W) numpy array
        tissue_maps: dict with keys 'muscle', 'endometrium', 'midline' each (H, W)
    """
    # Image reconstruction error
    img_err_path = config.get_error_map_path(case_name, 'image_errors', slice_num)
    if not os.path.exists(img_err_path):
        raise FileNotFoundError(f"Image error map not found: {img_err_path}")
    img_err = np.ascontiguousarray(
        np.fliplr(np.rot90(np.load(img_err_path).astype(np.float32), k=1))
    )

    # Per-tissue uncertainty maps
    tissue_maps = {}
    for tissue in config.TISSUES:
        path = config.get_error_map_path(case_name, f'seg_errors_{tissue}', slice_num)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Seg error map not found: {path}")
        tissue_maps[tissue] = np.ascontiguousarray(
            np.fliplr(np.rot90(np.load(path).astype(np.float32), k=1))
        )

    return img_err, tissue_maps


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
                    img_err, tissue_maps = load_error_maps(case_name, slice_idx)
                    annotation = annotation_slices[slice_idx]

                    data.append({
                        'case_name':   f"{case_name}_s{slice_idx}",
                        'slice_num':   slice_idx,
                        'annotation':  annotation,
                        'img_error':   img_err,
                        'muscle':      tissue_maps['muscle'],
                        'endometrium': tissue_maps['endometrium'],
                        'midline':      tissue_maps['midline'],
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
    """Convert numpy arrays in data dict to PyTorch tensors."""
    return {
        'case_name':   d['case_name'],
        'slice_num':   d['slice_num'],
        'annotation':  torch.from_numpy(d['annotation']).to(config.DEVICE),
        'img_error':   torch.from_numpy(d['img_error']).to(config.DEVICE),
        'muscle':      torch.from_numpy(d['muscle']).to(config.DEVICE),
        'endometrium': torch.from_numpy(d['endometrium']).to(config.DEVICE),
        'midline':      torch.from_numpy(d['midline']).to(config.DEVICE),
    }


def compute_error_map_bounds(data_list):
    """Compute min/max bounds for each map type across all cases."""
    keys = ['img_error', 'muscle', 'endometrium', 'midline']
    bounds = {}
    for k in keys:
        vals = [d[k] for d in data_list]
        lo = min(v.min().item() if isinstance(v, torch.Tensor) else v.min() for v in vals)
        hi = max(v.max().item() if isinstance(v, torch.Tensor) else v.max() for v in vals)
        bounds[k] = (float(lo), float(hi))
        print(f"  {k}: [{lo:.4f}, {hi:.4f}]")
    return bounds
