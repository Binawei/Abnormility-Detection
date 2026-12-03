"""
Separated Tissue Uncertainties Master Script
Run: python run_separated.py
"""

import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

import config
from data_loader import prepare_training_data, prepare_validation_data, to_tensor, compute_error_map_bounds
from optimization.gradient_descent import run_gradient_descent
from metrics import compute_all_metrics, average_metrics, print_metrics
from combine_maps import combine_maps_hard
from visualize import plot_training_curves, visualize_all_cases


def main():
    print("\n" + "="*80)
    print("SEPARATED TISSUE UNCERTAINTY APPROACH")
    print("Separate thresholds for muscle, endometrium, and midline")
    print("="*80)

    # Step 1: Load data
    print("\n" + "="*80)
    print("STEP 1: LOADING DATA")
    print("="*80)

    train_data = prepare_training_data()
    val_data   = prepare_validation_data()

    if not train_data or not val_data:
        print("✗ ERROR: No data loaded. Check paths in config.py")
        return

    train_tensors = [to_tensor(d) for d in train_data]
    val_tensors   = [to_tensor(d) for d in val_data]

    print("\nError map bounds:")
    bounds = compute_error_map_bounds(train_tensors)

    # Step 2: Gradient Descent
    print("\n" + "="*80)
    print("STEP 2: GRADIENT DESCENT OPTIMIZATION")
    print("="*80)

    best_params, history = run_gradient_descent(train_tensors, val_tensors, bounds)

    # Step 3: Evaluation
    print("\n" + "="*80)
    print("STEP 3: EVALUATION ON VALIDATION SET")
    print("="*80)

    metrics_list = []
    for data in val_tensors:
        pred = combine_maps_hard(
            data['img_error'], data['muscle'], data['endometrium'], data['midline'],
            torch.tensor(best_params['threshold_img']),
            torch.tensor(best_params['threshold_muscle']),
            torch.tensor(best_params['threshold_endo']),
            torch.tensor(best_params['threshold_cavity']),
        )
        m = compute_all_metrics(pred, data['annotation'])
        metrics_list.append(m)
        print(f"  {data['case_name']}: Dice = {m['dice']:.4f}")

    avg_metrics = average_metrics(metrics_list)
    print_metrics(avg_metrics, "Phase 2B — Average Validation Metrics")

    # Step 4: Visualizations
    print("\n" + "="*80)
    print("STEP 4: GENERATING VISUALIZATIONS")
    print("="*80)

    plot_training_curves(history, config.RESULTS_DIR)
    vis_dir = os.path.join(config.RESULTS_DIR, 'predictions')
    visualize_all_cases(val_tensors, best_params, vis_dir)

    # Step 5: Save results
    print("\n" + "="*80)
    print("STEP 5: SAVING RESULTS")
    print("="*80)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(config.RESULTS_DIR, 'best_params.json'), 'w') as f:
        json.dump(best_params, f, indent=2)
    np.save(os.path.join(config.RESULTS_DIR, 'history.npy'), history)
    with open(os.path.join(config.RESULTS_DIR, 'metrics.json'), 'w') as f:
        json.dump(avg_metrics, f, indent=2)

    print(f"\n✓ Results saved to: {config.RESULTS_DIR}")

    # Summary
    print("\n" + "="*80)
    print("PHASE 2B COMPLETE")
    print("="*80)
    for k, v in best_params.items():
        print(f"  {k}: {v:.4f}")
    print(f"\n  Validation Dice: {avg_metrics['dice']:.4f} ± {avg_metrics['dice_std']:.4f}")
    print("="*80 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        import traceback
        print(f"\n✗ ERROR: {e}")
        traceback.print_exc()
        sys.exit(1)
