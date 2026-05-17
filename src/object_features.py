"""Object detection features using YOLOv8."""

import numpy as np
from ultralytics import YOLO

# COCO class IDs
PERSON_CLS = 0
VEHICLE_CLS = {2, 5, 7}  # car, bus, truck


def compute_object_scores(bgr_frames, model=None):
    """Run YOLOv8 object detection on frames and compute aggregate scores.

    Parameters
    ----------
    bgr_frames : list of np.ndarray
        BGR color frames.
    model : YOLO, optional
        Pre-loaded YOLOv8 model. If None, loads yolov8n.pt.

    Returns
    -------
    dict
        'object_score': mean number of detected objects per frame.
        'person_score': mean person bounding-box area ratio per frame.
    """
    if model is None:
        model = YOLO("yolov8n.pt")

    person_ratios, obj_counts = [], []

    if not bgr_frames:
        return {"object_score": 0.0, "person_score": 0.0}

    # Batch process all frames
    # Ultralytics natively handles lists of numpy arrays and batches them internally
    results_list = model(bgr_frames, batch=16, verbose=False)

    for i, results in enumerate(results_list):
        img = bgr_frames[i]
        h, w = img.shape[:2]
        frame_area = h * w

        person_area = 0.0
        total_objects = 0

        for box in results.boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            total_objects += 1
            if cls_id == PERSON_CLS:
                area_ratio = (x2 - x1) * (y2 - y1) / frame_area
                person_area += area_ratio

        person_ratios.append(person_area)
        obj_counts.append(total_objects)

    return {
        "object_score": float(np.mean(obj_counts)),
        "person_score": float(np.mean(person_ratios)),
    }
