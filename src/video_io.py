"""Frame loading helpers for the Semantic ABR pipeline."""

import cv2
import glob
import os


def load_frames(frame_dir):
    """Load all JPG frames from a directory as BGR numpy arrays.

    Parameters
    ----------
    frame_dir : str
        Directory containing frame_*.jpg files.

    Returns
    -------
    tuple
        (list of file paths, list of BGR numpy arrays)
    """
    paths = sorted(glob.glob(os.path.join(frame_dir, "*.jpg")))
    frames = [cv2.imread(p) for p in paths]
    return paths, frames


def load_frames_gray(frame_dir):
    """Load all JPG frames from a directory as grayscale numpy arrays.

    Parameters
    ----------
    frame_dir : str
        Directory containing frame_*.jpg files.

    Returns
    -------
    tuple
        (list of file paths, list of grayscale numpy arrays)
    """
    paths = sorted(glob.glob(os.path.join(frame_dir, "*.jpg")))
    frames = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in paths]
    return paths, frames
