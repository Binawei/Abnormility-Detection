"""V10 loss functions."""

import torch


def dice_loss(predicted, target, smooth=1e-6):
    pred_flat   = predicted.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    return 1 - (2 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
