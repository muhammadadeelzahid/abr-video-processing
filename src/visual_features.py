"""Visual feature extraction: motion, spatial detail, edge density, texture, saliency."""

import cv2
import numpy as np
from skimage.measure import shannon_entropy
from skimage import color


# ── B1. Motion Score ──────────────────────────────────────────────────────────

def compute_motion_score(gray_frames):
    """Compute motion score using Farneback dense optical flow.

    Calculates the mean optical flow magnitude across consecutive frame pairs.
    A noise threshold of 1.0 pixel is applied to suppress sensor noise.

    Parameters
    ----------
    gray_frames : list of np.ndarray
        Grayscale frames (uint8).

    Returns
    -------
    float
        Mean optical flow magnitude across all frame pairs.
    """
    if len(gray_frames) < 2:
        return 0.0
    magnitudes = []
    for i in range(len(gray_frames) - 1):
        flow = cv2.calcOpticalFlowFarneback(
            gray_frames[i], gray_frames[i + 1], None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mag[mag < 1.0] = 0  # noise threshold
        magnitudes.append(np.mean(mag))
    return float(np.mean(magnitudes))


# ── B2. Spatial Detail Score ──────────────────────────────────────────────────

def compute_spatial_detail(gray_frames):
    """Compute spatial detail score using Laplacian variance.

    Higher values indicate more fine detail and sharpness in the frames.

    Parameters
    ----------
    gray_frames : list of np.ndarray
        Grayscale frames (uint8).

    Returns
    -------
    float
        Mean Laplacian variance across frames.
    """
    if not gray_frames:
        return 0.0
    scores = []
    for g in gray_frames:
        lap = cv2.Laplacian(g, cv2.CV_64F)
        scores.append(lap.var())
    return float(np.mean(scores))


# ── B3. Edge Density Score ────────────────────────────────────────────────────

def compute_edge_density(gray_frames):
    """Compute edge density as the ratio of Canny edge pixels to total pixels.

    Parameters
    ----------
    gray_frames : list of np.ndarray
        Grayscale frames (uint8).

    Returns
    -------
    float
        Mean edge pixel ratio across frames (0.0 to 1.0).
    """
    if not gray_frames:
        return 0.0
    densities = []
    for g in gray_frames:
        edges = cv2.Canny(g, 100, 200)
        densities.append(np.count_nonzero(edges) / edges.size)
    return float(np.mean(densities))


# ── B4. Texture Complexity Score ──────────────────────────────────────────────

def compute_texture_complexity(bgr_frames):
    """Compute texture complexity using Shannon entropy.

    Measures the information content of the grayscale intensity distribution.
    Higher entropy = more complex textures.

    Parameters
    ----------
    bgr_frames : list of np.ndarray
        BGR color frames.

    Returns
    -------
    float
        Mean Shannon entropy across frames.
    """
    if not bgr_frames:
        return 0.0
    entropies = []
    for img in bgr_frames:
        gray = color.rgb2gray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        entropies.append(shannon_entropy(gray))
    return float(np.mean(entropies))


# ── B6. Saliency Score ────────────────────────────────────────────────────────

def compute_saliency(bgr_frames):
    """Compute visual saliency using OpenCV Spectral Residual method.

    Parameters
    ----------
    bgr_frames : list of np.ndarray
        BGR color frames.

    Returns
    -------
    float
        Mean saliency map intensity across frames.
    """
    detector = cv2.saliency.StaticSaliencySpectralResidual_create()
    scores = []
    for img in bgr_frames:
        ok, sal_map = detector.computeSaliency(img)
        if ok:
            scores.append(float(np.mean(sal_map)))
    return float(np.mean(scores)) if scores else 0.0
