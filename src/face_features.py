"""Face detection features using OpenCV DNN face detector.

Uses OpenCV's built-in Haar cascade face detector as a fallback-free solution
that doesn't require external model downloads.
"""

import cv2
import numpy as np


def compute_face_score(bgr_frames):
    """Detect faces using OpenCV Haar cascade and compute mean face area ratio.

    Parameters
    ----------
    bgr_frames : list of np.ndarray
        BGR color frames.

    Returns
    -------
    float
        Mean face bounding-box area ratio (relative to frame area) across frames.
    """
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    ratios = []
    for img in bgr_frames:
        h, w = img.shape[:2]
        frame_area = h * w
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        face_area = 0.0
        for (x, y, fw, fh) in faces:
            face_area += (fw * fh) / frame_area
        ratios.append(face_area)
    return float(np.mean(ratios)) if ratios else 0.0
