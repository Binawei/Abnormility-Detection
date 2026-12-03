"""V10 Visualization utilities."""

import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from combine_maps import combine_maps_hard


def plot_finetune_curves(history, output_dir):
    """Plot VAE fine-tuning loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history['total_loss'], label='Total Loss')
    axes[0].plot(history['recon_loss'], label='Recon Loss')
    axes[0].set_title('Fine-tuning Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history['guidance_loss'], color='red', label='Guidance Loss')
    axes[1].set_title('Guidance Loss (drives error map localisation)')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'finetune_curves.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved: finetune_curves.png")


def plot_threshold_curves(history, output_dir):
    """Plot threshold optimization curves."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))

    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'],   label='Val')
    axes[0].set_title('Training Progress')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Dice Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for i, (key, title, color) in enumerate([
        ('threshold_img',    'Image Error Threshold',    'red'),
        ('threshold_muscle', 'Muscle Threshold',         'blue'),
        ('threshold_endo',   'Endometrium Threshold',    'green'),
        ('threshold_cavity', 'Midline Threshold',         'purple'),
    ]):
        axes[i+1].plot(history[key], color=color)
        axes[i+1].set_title(title)
        axes[i+1].set_xlabel('Epoch')
        axes[i+1].set_ylabel('Threshold Value')
        axes[i+1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'threshold_curves.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved: threshold_curves.png")


def visualize_all_cases(val_tensors, best_params, output_dir):
    """Save prediction visualizations for all validation cases."""
    os.makedirs(output_dir, exist_ok=True)

    for d in val_tensors:
        pred = combine_maps_hard(
            d['img_error'], d['muscle'], d['endometrium'], d['midline'],
            torch.tensor(best_params['threshold_img']),
            torch.tensor(best_params['threshold_muscle']),
            torch.tensor(best_params['threshold_endo']),
            torch.tensor(best_params['threshold_cavity']),
        )

        img_err = d['img_error'].cpu().numpy()
        muscle  = d['muscle'].cpu().numpy()
        ann     = d['annotation'].cpu().numpy()
        pred_np = pred.cpu().numpy()
        image   = d['image'].cpu().numpy().squeeze()

        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        fig.suptitle(d['case_name'], fontsize=11)

        axes[0].imshow(image,   cmap='gray');        axes[0].set_title('Image');             axes[0].axis('off')
        axes[1].imshow(img_err, cmap='hot');         axes[1].set_title('VAE Error (V10)');   axes[1].axis('off')
        axes[2].imshow(muscle,  cmap='hot');         axes[2].set_title('Muscle Uncertainty'); axes[2].axis('off')
        axes[3].imshow(ann,     cmap='gray');        axes[3].set_title('Ground Truth');       axes[3].axis('off')
        axes[4].imshow(pred_np, cmap='gray');        axes[4].set_title('Prediction');         axes[4].axis('off')

        plt.tight_layout()
        fname = f"{d['case_name'].replace(' ', '_')}_v10.png"
        plt.savefig(os.path.join(output_dir, fname), dpi=120, bbox_inches='tight')
        plt.close()
        print(f"  ✓ {d['case_name']}")
