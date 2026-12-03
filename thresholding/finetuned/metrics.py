"""V10 evaluation metrics."""

import torch
import numpy as np


def compute_all_metrics(predicted, target, smooth=1e-6):
    if not isinstance(predicted, torch.Tensor):
        predicted = torch.from_numpy(predicted)
    if not isinstance(target, torch.Tensor):
        target = torch.from_numpy(target)

    p = predicted.view(-1).float()
    t = target.view(-1).float()

    tp  = (p * t).sum()
    fp  = (p * (1 - t)).sum()
    fn  = ((1 - p) * t).sum()

    dice      = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)
    iou       = (tp + smooth) / (tp + fp + fn + smooth)
    precision = (tp + smooth) / (tp + fp + smooth)
    recall    = (tp + smooth) / (tp + fn + smooth)

    return {
        'dice':      dice.item(),
        'iou':       iou.item(),
        'precision': precision.item(),
        'recall':    recall.item(),
        'f1':        dice.item(),
    }


def average_metrics(metrics_list):
    keys = metrics_list[0].keys()
    averaged = {}
    for key in keys:
        values = [m[key] for m in metrics_list]
        averaged[key]              = float(np.mean(values))
        averaged[f'{key}_std']     = float(np.std(values))
    return averaged


def print_metrics(metrics, title="Metrics"):
    print(f"\n{title}:")
    print("-" * 40)
    for key, value in metrics.items():
        if not key.endswith('_std'):
            std = metrics.get(f'{key}_std', None)
            if std is not None:
                print(f"  {key:12s}: {value:.4f} ± {std:.4f}")
            else:
                print(f"  {key:12s}: {value:.4f}")
    print("-" * 40)
