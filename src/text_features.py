"""Text detection features using EasyOCR."""

import cv2
import numpy as np
import easyocr


def compute_text_score(frame_paths, reader=None):
    """Detect text regions using EasyOCR and compute mean text area ratio.

    Parameters
    ----------
    frame_paths : list of str
        Paths to frame image files.
    reader : easyocr.Reader, optional
        Pre-initialized EasyOCR reader. If None, creates one (CPU mode).

    Returns
    -------
    float
        Mean text bounding-box area ratio (relative to frame area) across frames.
    """
    if reader is None:
        reader = easyocr.Reader(["en"], gpu=False)

    if not frame_paths:
        return 0.0

    ratios = []
    
    # Read text for all frames in a batch (runs much faster on GPU)
    batch_results = reader.readtext_batched(frame_paths, batch_size=16)

    for p, results in zip(frame_paths, batch_results):
        img = cv2.imread(p)
        if img is None:
            ratios.append(0.0)
            continue
            
        h, w = img.shape[:2]
        frame_area = h * w
        text_area = 0.0
        
        for (bbox, text, conf) in results:
            if conf > 0.3:
                tl, _, br, _ = bbox
                text_area += abs(br[0] - tl[0]) * abs(br[1] - tl[1])
                
        ratios.append(text_area / frame_area)
        
    return float(np.mean(ratios))
