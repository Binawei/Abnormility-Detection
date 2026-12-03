"""
Visualization functions for Phase 2B results.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import os
from combine_maps import combine_maps_hard
import config


def plot_training_curves(history, output_dir):
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    epochs = range(1, len(history['train_loss']) + 1)

    axes[0].plot(epochs, history['train_loss'], label='Train', linewidth=2)
    axes[0].plot(epochs, history['val_loss'],   label='Val',   linewidth=2)
    axes[0].set_title('Training Progress', fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Dice Loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for i, (key, color, label) in enumerate([
        ('threshold_img',    'red',    'Image Error'),
        ('threshold_muscle', 'blue',   'Muscle'),
        ('threshold_endo',   'green',  'Endometrium'),
        ('threshold_cavity', 'purple', 'Midline'),
    ]):
        axes[i+1].plot(epochs, history[key], color=color, linewidth=2)
        axes[i+1].set_title(f'{label} Threshold', fontweight='bold')
        axes[i+1].set_xlabel('Epoch')
        axes[i+1].set_ylabel('Threshold Value')
        axes[i+1].grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: training_curves.png")


def visualize_prediction(data, params, output_dir):
    """Visualize prediction for one case."""
    def to_np(x):
        return x.cpu().numpy() if isinstance(x, torch.Tensor) else x

    predicted = combine_maps_hard(
        data['img_error'], data['muscle'], data['endometrium'], data['midline'],
        torch.tensor(params['threshold_img']),
        torch.tensor(params['threshold_muscle']),
        torch.tensor(params['threshold_endo']),
        torch.tensor(params['threshold_cavity']),
    )

    predicted    = to_np(predicted)
    annotation   = to_np(data['annotation'])
    img_err      = to_np(data['img_error'])
    muscle       = to_np(data['muscle'])
    endometrium  = to_np(data['endometrium'])
    midline       = to_np(data['midline'])

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    # Row 1: input maps + ground truth
    for ax, arr, title, cmap in zip(
        axes[0],
        [img_err, muscle, endometrium, midline],
        ['Image Reconstruction Error', 'Muscle Uncertainty',
         'Endometrium Uncertainty', 'Midline Uncertainty'],
        ['hot', 'hot', 'hot', 'hot']
    ):
        im = ax.imshow(arr, cmap=cmap, vmin=0, vmax=0.5)
        ax.set_title(title, fontweight='bold')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)

    # Row 2: prediction, GT, comparison, overlay
    axes[1, 0].imshow(predicted,  cmap='gray', vmin=0, vmax=1)
    axes[1, 0].set_title('Prediction', fontweight='bold')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(annotation, cmap='gray', vmin=0, vmax=1)
    axes[1, 1].set_title('Ground Truth', fontweight='bold')
    axes[1, 1].axis('off')

    comparison = np.zeros((*predicted.shape, 3))
    comparison[..., 1] = np.logical_and(predicted > 0.5, annotation > 0.5)
    comparison[..., 0] = np.logical_xor(predicted > 0.5, annotation > 0.5)
    axes[1, 2].imshow(comparison)
    axes[1, 2].set_title('Comparison\n🟢 Correct 🔴 Error', fontweight='bold')
    axes[1, 2].axis('off')

    overlay = np.stack([img_err / (img_err.max() + 1e-8)] * 3, axis=-1)
    overlay[annotation > 0.5, 1] = 1
    overlay[predicted  > 0.5, 0] = 1
    axes[1, 3].imshow(overlay)
    axes[1, 3].set_title('Overlay\n🟢 GT 🔴 Pred 🟡 Overlap', fontweight='bold')
    axes[1, 3].axis('off')

    param_text = "\n".join([f"{k} = {v:.3f}" for k, v in params.items()])
    fig.text(0.98, 0.02, param_text, ha='right', va='bottom', fontsize=9,
             family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle(f"{data['case_name']} — Phase 2B Separated", fontsize=13, fontweight='bold')
    plt.tight_layout()

    fname = f"{data['case_name'].replace(' ', '_')}_phase2b.png"
    plt.savefig(os.path.join(output_dir, fname), dpi=120, bbox_inches='tight')
    plt.close()


def visualize_all_cases(data_list, params, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nGenerating visualizations...")
    for data in data_list:
        visualize_prediction(data, params, output_dir)
        print(f"  ✓ {data['case_name']}")
