"""
V10 VAE Fine-tuner.
Loads the pretrained V7 VAE and fine-tunes it on annotated abnormal cases.

Fine-tuning loss:
    L = reconstruction_loss + beta * KL + lambda_seg * guidance_loss

guidance_loss: pushes reconstruction error to be HIGH inside annotated regions
               and LOW outside, making the error map spatially meaningful.
"""

import torch
import torch.nn as nn
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from model import CVAE
sys.path.insert(0, os.path.dirname(__file__))
import config
from combine_maps import combine_maps_soft


def vae_reconstruction_loss(recon, original):
    return nn.functional.mse_loss(recon, original, reduction='mean')


def kl_loss(mu, logvar):
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


def guidance_loss(img_error, muscle, endometrium, midline, annotation, threshold_params):
    """
    Guidance loss using combine_maps_soft so the VAE is trained to produce
    error maps that, when combined with seg maps via soft thresholds, overlap
    with the annotation.

    Loss = 1 - (soft combined map ∩ annotation) / (soft combined map ∪ annotation)
    """
    combined = combine_maps_soft(
        img_error, muscle, endometrium, midline,
        threshold_params['threshold_img'],
        threshold_params['threshold_muscle'],
        threshold_params['threshold_endo'],
        threshold_params['threshold_cavity'],
        steepness=config.STEEPNESS
    )
    intersection = (combined * annotation).sum()
    union = combined.sum() + annotation.sum() - intersection
    return 1.0 - intersection / (union + 1e-6)


def finetune_vae(train_data, threshold_params):
    """
    Fine-tune the V7 VAE on annotated training cases.

    Args:
        train_data: list of tensor dicts from data_loader.to_tensor()

    Returns:
        Fine-tuned CVAE model
        history dict
    """
    print("\n" + "="*80)
    print("V10: FINE-TUNING VAE ON ANNOTATED CASES")
    print("="*80)

    # Load pretrained V7 model
    if not os.path.exists(config.VAE_CHECKPOINT):
        raise FileNotFoundError(f"V7 checkpoint not found: {config.VAE_CHECKPOINT}")

    model = CVAE(latent_dim=config.LATENT_DIM).to(config.DEVICE)
    checkpoint = torch.load(config.VAE_CHECKPOINT, map_location=config.DEVICE)

    # Handle different checkpoint formats
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict)
    print(f"✓ Loaded V7 checkpoint from: {config.VAE_CHECKPOINT}")

    # All weights unfrozen
    for param in model.parameters():
        param.requires_grad = True

    optimizer = torch.optim.Adam(model.parameters(), lr=config.FINETUNE_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

    history = {'total_loss': [], 'recon_loss': [], 'kl_loss': [], 'guidance_loss': []}
    best_loss = float('inf')
    patience_counter = 0

    print(f"\nFine-tuning for up to {config.FINETUNE_EPOCHS} epochs...")
    print(f"LR: {config.FINETUNE_LR} | beta: {config.FINETUNE_BETA} | lambda: {config.FINETUNE_LAMBDA}")
    print(f"Initial thresholds: {threshold_params}")
    print("="*80)

    for epoch in range(config.FINETUNE_EPOCHS):
        model.train()
        epoch_losses = {'total': 0, 'recon': 0, 'kl': 0, 'guidance': 0}

        for d in train_data:
            optimizer.zero_grad()

            image      = d['image']        # (1, H, W)
            annotation = d['annotation']   # (H, W)
            muscle     = d['muscle']        # (H, W)
            endometrium = d['endometrium']  # (H, W)
            midline     = d['midline']        # (H, W)

            recon, mu, logvar = model(image.unsqueeze(0))  # (1,1,H,W)
            img_error = torch.abs(recon.squeeze(0).squeeze(0) - image.squeeze(0))  # (H,W)

            l_recon    = vae_reconstruction_loss(recon.squeeze(0), image)
            l_kl       = kl_loss(mu, logvar)
            l_guidance = guidance_loss(img_error, muscle, endometrium, midline,
                                       annotation, threshold_params)

            loss = l_recon + config.FINETUNE_BETA * l_kl + config.FINETUNE_LAMBDA * l_guidance
            loss.backward()
            optimizer.step()

            epoch_losses['total']    += loss.item()
            epoch_losses['recon']    += l_recon.item()
            epoch_losses['kl']       += l_kl.item()
            epoch_losses['guidance'] += l_guidance.item()

        n = len(train_data)
        for k in epoch_losses:
            epoch_losses[k] /= n

        history['total_loss'].append(epoch_losses['total'])
        history['recon_loss'].append(epoch_losses['recon'])
        history['kl_loss'].append(epoch_losses['kl'])
        history['guidance_loss'].append(epoch_losses['guidance'])

        scheduler.step(epoch_losses['total'])

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{config.FINETUNE_EPOCHS} | "
                  f"Total: {epoch_losses['total']:.4f} | "
                  f"Recon: {epoch_losses['recon']:.4f} | "
                  f"KL: {epoch_losses['kl']:.4f} | "
                  f"Guidance: {epoch_losses['guidance']:.4f}")

        if epoch_losses['total'] < best_loss - 1e-5:
            best_loss = epoch_losses['total']
            torch.save(model.state_dict(), config.FINETUNED_VAE_PATH)
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= config.FINETUNE_PATIENCE:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    # Load best weights
    model.load_state_dict(torch.load(config.FINETUNED_VAE_PATH, map_location=config.DEVICE))
    print(f"\n✓ Fine-tuning complete. Best loss: {best_loss:.4f}")
    print(f"✓ Saved to: {config.FINETUNED_VAE_PATH}")

    return model, history


def compute_image_error_maps(model, data_list):
    """
    Compute pixel-wise reconstruction error maps using the fine-tuned VAE.

    Args:
        model: Fine-tuned CVAE
        data_list: list of tensor dicts

    Returns:
        data_list with 'img_error' key added to each dict
    """
    model.eval()
    with torch.no_grad():
        for d in data_list:
            image = d['image']  # (1, H, W)
            recon, _, _ = model(image.unsqueeze(0))  # (1, 1, H, W)
            error = torch.abs(recon.squeeze(0).squeeze(0) - image.squeeze(0))  # (H, W)
            d['img_error'] = error

    print(f"✓ Computed image error maps for {len(data_list)} slices")
    return data_list
