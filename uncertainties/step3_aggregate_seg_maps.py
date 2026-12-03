"""
Step 1.3: Aggregate Segmentation Maps
Combine 3-channel uncertainty maps into single channel using MAX aggregation.

Input:
    - error_maps/normal/seg_uncertainties/*.npy (3, H, W)
    - error_maps/abnormal/seg_uncertainties/*.npy (3, H, W)

Process:
    1. Load 3-channel uncertainties
    2. Aggregate using MAX: aggregated = max(uncertainties, axis=0)
    3. Flip direction: seg_error = -aggregated
       (Now higher value = more uncertain = more abnormal)

Output:
    - error_maps/normal/seg_errors_aggregated/*.npy (H, W)
    - error_maps/abnormal/seg_errors_aggregated/*.npy (H, W)
"""

import os
import numpy as np
from tqdm import tqdm


def aggregate_uncertainty_maps():
    """Aggregate 3-channel uncertainty maps into single channel using MAX."""
    
    print("="*60)
    print("STEP 1.3: Aggregate Segmentation Uncertainty Maps")
    print("="*60)
    print("\nAggregation method: MAX across 3 classes")
    print("Direction flip: seg_error = -max(uncertainties)")
    print("  Before: 0=uncertain, 0.5=confident")
    print("  After:  -0.5=confident, 0=uncertain")
    
    v9_dir = os.path.dirname(__file__)
    
    total_processed = 0
    
    for label in ['normal', 'abnormal']:
        input_dir = os.path.join(v9_dir, "error_maps", label, "seg_uncertainties")
        output_dir = os.path.join(v9_dir, "error_maps", label, "seg_errors_aggregated")
        os.makedirs(output_dir, exist_ok=True)
        
        if not os.path.exists(input_dir):
            print(f"\nWarning: Input directory not found: {input_dir}")
            print(f"Please run step2_generate_seg_uncertainties.py first.")
            continue
        
        files = sorted([f for f in os.listdir(input_dir) if f.endswith('.npy')])
        
        if len(files) == 0:
            print(f"\nWarning: No files found in {input_dir}")
            continue
        
        print(f"\nProcessing {label} segmentation maps...")
        
        for fname in tqdm(files, desc=f"Aggregating {label}"):
            try:
                # Load 3-channel uncertainties
                input_path = os.path.join(input_dir, fname)
                uncertainties = np.load(input_path)  # (3, H, W)
                
                if uncertainties.shape[0] != 3:
                    print(f"\nWarning: Unexpected shape {uncertainties.shape} for {fname}")
                    continue
                
                # Aggregate using MAX
                aggregated = np.max(uncertainties, axis=0)  # (H, W)
                
                # Flip direction: higher = more abnormal
                # Original: 0=uncertain (prob~0.5), 0.5=confident (prob~0 or 1)
                # Flipped: -0.5=confident, 0=uncertain
                # seg_error = -aggregated  # Now range [-0.5, 0]

                seg_error = aggregated

                # Save aggregated map
                output_path = os.path.join(output_dir, fname)
                np.save(output_path, seg_error)
                
                total_processed += 1
                
            except Exception as e:
                print(f"\nWarning: Failed to process {fname}: {e}")
                continue
        
        print(f"✓ Processed {len(files)} {label} images")
        print(f"  Saved to: {output_dir}")
    
    print("\n" + "="*60)
    print("STEP 1.3 COMPLETE")
    print("="*60)
    print(f"Total files aggregated: {total_processed}")
    print(f"\nValue ranges after aggregation:")
    print(f"  seg_error: [-0.5, 0]")
    print(f"    -0.5 = confident (prob close to 0 or 1)")
    print(f"     0.0 = uncertain (prob close to 0.5)")


if __name__ == "__main__":
    aggregate_uncertainty_maps()
