"""Normalization utilities for feature scores."""

import numpy as np


def minmax_normalize(values, epsilon=1e-8):
    """Min-max normalize a list/array to [0, 1]."""
    arr = np.array(values, dtype=float)
    lo, hi = arr.min(), arr.max()
    return ((arr - lo) / (hi - lo + epsilon)).tolist()


def vmaf_normalize(value):
    """Normalize VMAF score (0-100) to [0, 1]."""
    return float(value / 100.0)


def psnr_normalize(value):
    """Normalize PSNR value to [0, 1]. Maps 20-50 dB range."""
    return float(np.clip((value - 20.0) / 30.0, 0.0, 1.0))


def ssim_normalize(value):
    """Normalize SSIM value (already in [0, 1])."""
    return float(np.clip(value, 0.0, 1.0))
