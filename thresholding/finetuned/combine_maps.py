"""
V10 map combination — logical AND (soft for training, hard for evaluation).
Prediction = (img > θ_img) AND (muscle > θ_muscle) AND (endo > θ_endo) AND (midline > θ_midline)
"""

import torch
from soft_threshold import soft_threshold, hard_threshold


def combine_maps_soft(img_error, muscle, endometrium, midline,
                      threshold_img, threshold_muscle, threshold_endo, threshold_midline,
                      steepness=50):
    # Soft AND: product of sigmoids (differentiable approximation)
    return (soft_threshold(img_error,    threshold_img,    steepness) *
            soft_threshold(muscle,       threshold_muscle, steepness) *
            soft_threshold(endometrium,  threshold_endo,   steepness) *
            soft_threshold(midline,      threshold_midline, steepness))


def combine_maps_hard(img_error, muscle, endometrium, midline,
                      threshold_img, threshold_muscle, threshold_endo, threshold_midline):
    # Hard AND: explicit logical AND across all four binary maps
    m_img    = hard_threshold(img_error,   threshold_img).bool()
    m_muscle = hard_threshold(muscle,      threshold_muscle).bool()
    m_endo   = hard_threshold(endometrium, threshold_endo).bool()
    m_midline = hard_threshold(midline,      threshold_midline).bool()
    return torch.logical_and(
               torch.logical_and(m_img, m_muscle),
               torch.logical_and(m_endo, m_midline)
           ).float()
