"""
Split 3-channel seg_uncertainties into per-tissue maps.
Run this once before running the phase2b pipeline.

Input:
    error_maps/abnormal/seg_uncertainties/*.npy  (3, H, W)

Output:
    error_maps/abnormal/seg_errors_muscle/*.npy       (H, W)
    error_maps/abnormal/seg_errors_endometrium/*.npy  (H, W)
    error_maps/abnormal/seg_errors_cavity/*.npy       (H, W)
"""

import os
import numpy as np
from tqdm import tqdm

V9_DIR   = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
IN_DIR   = os.path.join(V9_DIR, 'error_maps', 'abnormal', 'seg_uncertainties')

TISSUES  = ['muscle', 'endometrium', 'midline']   # channel order from U-Net
OUT_DIRS = {
    t: os.path.join(V9_DIR, 'error_maps', 'abnormal', f'seg_errors_{t}')
    for t in TISSUES
}
for d in OUT_DIRS.values():
    os.makedirs(d, exist_ok=True)

files = sorted([f for f in os.listdir(IN_DIR) if f.endswith('.npy')])
print(f"Found {len(files)} files in {IN_DIR}\n")

for fname in tqdm(files, desc="Splitting"):
    unc = np.load(os.path.join(IN_DIR, fname))   # (3, H, W)
    if unc.shape[0] != 3:
        print(f"  ✗ Unexpected shape {unc.shape} for {fname}, skipping")
        continue
    for i, tissue in enumerate(TISSUES):
        np.save(os.path.join(OUT_DIRS[tissue], fname), unc[i])

print("\n✓ Done. Per-tissue maps saved to:")
for t, d in OUT_DIRS.items():
    print(f"  {t}: {d}")
