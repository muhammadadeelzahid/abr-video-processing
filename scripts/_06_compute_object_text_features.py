"""Step 06: Compute object, face, and text features."""

import os
import sys
import glob
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.video_io import load_frames
from src.object_features import compute_object_scores
from src.face_features import compute_face_score
from src.text_features import compute_text_score
from tqdm import tqdm


def run(cfg):
    """Compute object/face/text features for each segment."""
    base_dir = cfg["output"]["base_dir"]
    metadata_dir = cfg["output"]["metadata_dir"]
    video_name = cfg["video"]["name"]
    yolo_model_name = cfg["features"]["yolo_model"]

    print("\n" + "=" * 60)
    print("Step 06: Computing object, face, and text features")
    print("=" * 60)

    os.makedirs(metadata_dir, exist_ok=True)

    # Load YOLO model once
    from ultralytics import YOLO
    print(f"  Loading YOLO model: {yolo_model_name}")
    yolo_model = YOLO(yolo_model_name)

    # Load EasyOCR reader once
    import easyocr
    import torch
    use_gpu = torch.cuda.is_available()
    print(f"  Loading EasyOCR reader (GPU: {use_gpu})...")
    ocr_reader = easyocr.Reader(["en"], gpu=use_gpu)

    # Get segment frame directories
    frames_base = os.path.join(base_dir, "frames", "original")
    seg_dirs = sorted([
        d for d in os.listdir(frames_base)
        if os.path.isdir(os.path.join(frames_base, d))
    ])

    rows = []
    for i, seg_name in enumerate(tqdm(seg_dirs, desc="Object/face/text")):
        frame_dir = os.path.join(frames_base, seg_name)
        paths, bgr_frames = load_frames(frame_dir)

        # Object detection
        obj_scores = compute_object_scores(bgr_frames, model=yolo_model)

        # Face detection
        face_score = compute_face_score(bgr_frames)

        # Text detection
        text_score = compute_text_score(paths, reader=ocr_reader)

        row = {
            "segment_index": i,
            "object_score": obj_scores["object_score"],
            "person_score": obj_scores["person_score"],
            "face_score": face_score,
            "text_score": text_score,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(metadata_dir, f"{video_name}_objects.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Done — object/face/text features saved to {csv_path}")
    return df


if __name__ == "__main__":
    from src.config import load_config
    cfg = load_config()
    run(cfg)
