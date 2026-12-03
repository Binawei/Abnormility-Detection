"""
V10 soft/hard thresholding utilities.
"""

import torch


def soft_threshold(x, threshold, steepness=50):
    return torch.sigmoid(steepness * (x - threshold))


def hard_threshold(x, threshold):
    return (x > threshold).float()
