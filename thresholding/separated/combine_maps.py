"""
Combine per-tissue error maps using logical AND (soft version for training,
hard version for evaluation).

Prediction = (img > θ_img) AND (muscle > θ_muscle) AND (endo > θ_endo) AND (midline > θ_midline)
"""

import torch
from soft_threshold import soft_threshold, hard_threshold


def combine_maps_soft(img_error, muscle, endometrium, midline,
                      threshold_img, threshold_muscle, threshold_endo, threshold_midline,
                      steepness=50):
    """
    Differentiable AND combination using soft thresholds (product of sigmoids).
    """
    m_img    = soft_threshold(img_error,    threshold_img,    steepness)
    m_muscle = soft_threshold(muscle,       threshold_muscle, steepness)
    m_endo   = soft_threshold(endometrium,  threshold_endo,   steepness)
    m_midline = soft_threshold(midline,       threshold_midline, steepness)
    return m_img * m_muscle * m_endo * m_midline  # differentiable AND: product of sigmoids, equivalent to logical AND but gradient-preserving



# def combine_maps_hard(img_error, muscle, endometrium, midline,
#                       threshold_img, threshold_muscle, threshold_endo, threshold_cavity):
#     """
#     Hard AND combination for final evaluation using element-wise logical AND.
#     """
#     m_img    = hard_threshold(img_error,   threshold_img)
#     m_muscle = hard_threshold(muscle,      threshold_muscle)
#     m_endo   = hard_threshold(endometrium, threshold_endo)
#     m_cavity = hard_threshold(midline,      threshold_cavity)
#
#     return torch.logical_and(
#         torch.logical_and(m_img, m_muscle),
#         torch.logical_and(m_endo, m_cavity)
#     ).to(m_img.dtype)

def combine_maps_hard(img_error, muscle, endometrium, midline,
                      threshold_img, threshold_muscle, threshold_endo, threshold_midline):
    """
    Hard AND combination for final evaluation.
    """
    m_img    = hard_threshold(img_error,   threshold_img)
    m_muscle = hard_threshold(muscle,      threshold_muscle)
    m_endo   = hard_threshold(endometrium, threshold_endo)
    m_midline = hard_threshold(midline,      threshold_midline)
    return (m_img * m_muscle * m_endo * m_midline).clamp(0, 1)
   # return m_img * m_muscle * m_endo * m_midline  #Numpy logical AND to combine them, make sure it is element-wise torch.logical AND
