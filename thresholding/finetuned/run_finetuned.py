"""
Finetuned VAE Master Script — VAE Fine-tuning with Separated Tissue Thresholds
Run: python run_finetuned.py

Pipeline:
  1. Load annotated training and validation cases
  2. Fine-tune VAE with segmentation guidance loss (unfrozen weights)
  3. Compute new image error maps using fine-tuned VAE
  4. Learn per-tissue thresholds via gradient descent
  5. Evaluate and visualize
"""

import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

import config
from data_loader import prepare_training_data, prepare_validation_data, to_tensor, compute_bounds
from finetune_vae import finetune_vae, compute_image_error_maps
from optimization.gradient_descent import run_gradient_descent
from metrics import compute_all_metrics, average_metrics, print_metrics
from combine_maps import combine_maps_hard
from visualize import plot_finetune_curves, plot_threshold_curves, visualize_all_cases


def main():
    print("\n" + "="*80)
    print("FINETUNED VAE + SEPARATED TISSUE THRESHOLDS")
    print("="*80)
    print(f"Device: {config.DEVICE}")

    # -------------------------------------------------------------------------
    # STEP 1: Load data
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 1: LOADING DATA")
    print("="*80)

    train_data = prepare_training_data()
    val_data   = prepare_validation_data()

    if not train_data or not val_data:
        print("ERROR: No data loaded. Check paths in config.py")
        return

    train_tensors = [to_tensor(d) for d in train_data]
    val_tensors   = [to_tensor(d) for d in val_data]

    # -------------------------------------------------------------------------
    # STEP 2: Fine-tune VAE
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 2: FINE-TUNING VAE")
    print("="*80)

    initial_thresholds = {
        'threshold_img':    torch.tensor(config.INITIAL_PARAMS['threshold_img'],    device=config.DEVICE),
        'threshold_muscle': torch.tensor(config.INITIAL_PARAMS['threshold_muscle'], device=config.DEVICE),
        'threshold_endo':   torch.tensor(config.INITIAL_PARAMS['threshold_endo'],   device=config.DEVICE),
        'threshold_cavity': torch.tensor(config.INITIAL_PARAMS['threshold_cavity'], device=config.DEVICE),
    }
    finetuned_model, finetune_history = finetune_vae(train_tensors, initial_thresholds)

    # -------------------------------------------------------------------------
    # STEP 3: Compute new image error maps
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 3: COMPUTING IMAGE ERROR MAPS (fine-tuned VAE)")
    print("="*80)

    train_tensors = compute_image_error_maps(finetuned_model, train_tensors)
    val_tensors   = compute_image_error_maps(finetuned_model, val_tensors)

    # Print error map stats
    img_errors = [d['img_error'].cpu().numpy() for d in train_tensors]
    all_errors = np.concatenate([e.flatten() for e in img_errors])
    print(f"\n  Image error stats (training): "
          f"min={all_errors.min():.4f}, max={all_errors.max():.4f}, "
          f"mean={all_errors.mean():.4f}")

    # -------------------------------------------------------------------------
    # STEP 4: Compute bounds and optimize thresholds
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 4: THRESHOLD OPTIMIZATION")
    print("="*80)

    print("\nError map bounds:")
    bounds = compute_bounds(train_tensors)

    # Update img_error bounds from actual fine-tuned maps
    img_vals = [d['img_error'].cpu().numpy() for d in train_tensors]
    bounds['img_error'] = (
        float(min(v.min() for v in img_vals)),
        float(max(v.max() for v in img_vals))
    )
    print(f"  img_error (fine-tuned): [{bounds['img_error'][0]:.4f}, {bounds['img_error'][1]:.4f}]")

    best_params, threshold_history = run_gradient_descent(train_tensors, val_tensors, bounds)

    # -------------------------------------------------------------------------
    # STEP 5: Evaluation
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 5: EVALUATION ON VALIDATION SET")
    print("="*80)

    metrics_list = []
    for d in val_tensors:
        pred = combine_maps_hard(
            d['img_error'], d['muscle'], d['endometrium'], d['midline'],
            torch.tensor(best_params['threshold_img']),
            torch.tensor(best_params['threshold_muscle']),
            torch.tensor(best_params['threshold_endo']),
            torch.tensor(best_params['threshold_cavity']),
        )
        m = compute_all_metrics(pred, d['annotation'])
        metrics_list.append(m)
        print(f"  {d['case_name']}: Dice = {m['dice']:.4f}")

    avg_metrics = average_metrics(metrics_list)
    print_metrics(avg_metrics, "V10 — Average Validation Metrics")

    # -------------------------------------------------------------------------
    # STEP 6: Visualizations
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 6: GENERATING VISUALIZATIONS")
    print("="*80)

    plot_finetune_curves(finetune_history, config.RESULTS_DIR)
    plot_threshold_curves(threshold_history, config.RESULTS_DIR)
    vis_dir = os.path.join(config.RESULTS_DIR, 'predictions')
    visualize_all_cases(val_tensors, best_params, vis_dir)

    # -------------------------------------------------------------------------
    # STEP 7: Save results
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 7: SAVING RESULTS")
    print("="*80)

    with open(os.path.join(config.RESULTS_DIR, 'best_params.json'), 'w') as f:
        json.dump(best_params, f, indent=2)
    with open(os.path.join(config.RESULTS_DIR, 'metrics.json'), 'w') as f:
        json.dump(avg_metrics, f, indent=2)
    np.save(os.path.join(config.RESULTS_DIR, 'finetune_history.npy'), finetune_history)
    np.save(os.path.join(config.RESULTS_DIR, 'threshold_history.npy'), threshold_history)

    print(f"\n✓ Results saved to: {config.RESULTS_DIR}")

    # Summary
    print("\n" + "="*80)
    print("V10 COMPLETE")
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
        print(f"\nERROR: {e}")
        traceback.print_exc()
        sys.exit(1)
