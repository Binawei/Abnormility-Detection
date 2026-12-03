"""
Soft thresholding function for differentiable optimization.
"""

import torch


def soft_threshold(x, threshold, steepness=10):
    """Differentiable sigmoid approximation of hard thresholding."""
    return torch.sigmoid(steepness * (x - threshold))


def hard_threshold(x, threshold):
    """Hard thresholding for final evaluation."""
    return (x > threshold).float()
