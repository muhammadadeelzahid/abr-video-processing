"""Step 05: Compute visual features (motion, spatial, edge, texture, saliency, scene cuts)."""

import os
import sys
import glob
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.video_io import load_frames, load_frames_gray
from src.visual_features import (
    compute_motion_score,
    compute_spatial_detail,
    compute_edge_density,
    compute_texture_complexity,
    compute_saliency,
)
from src.scene_features import detect_scene_cuts, map_cuts_to_segments
from tqdm import tqdm


def _compute_visual(args):
    i, seg_name, frames_base, scene_counts = args
    frame_dir = os.path.join(frames_base, seg_name)
    paths, bgr_frames = load_frames(frame_dir)
    _, gray_frames = load_frames_gray(frame_dir)

    return {
        "segment_index": i,
        "motion_score": compute_motion_score(gray_frames),
        "spatial_detail_score": compute_spatial_detail(gray_frames),
        "edge_density_score": compute_edge_density(gray_frames),
        "texture_complexity_score": compute_texture_complexity(bgr_frames),
        "saliency_score": compute_saliency(bgr_frames),
        "scene_cut_count": scene_counts[i] if i < len(scene_counts) else 0,
    }


def run(cfg):
    """Compute visual features for each segment."""
    base_dir = cfg["output"]["base_dir"]
    metadata_dir = cfg["output"]["metadata_dir"]
    video_name = cfg["video"]["name"]
    input_path = cfg["video"]["input_path"]
    seg_dur = cfg["video"]["segment_duration"]
    threshold = cfg["features"]["scene_detect_threshold"]

    print("\n" + "=" * 60)
    print("Step 05: Computing visual features")
    print("=" * 60)

    os.makedirs(metadata_dir, exist_ok=True)

    # Get segment frame directories
    frames_base = os.path.join(base_dir, "frames", "original")
    seg_dirs = sorted([
        d for d in os.listdir(frames_base)
        if os.path.isdir(os.path.join(frames_base, d))
    ])
    num_segs = len(seg_dirs)

    # Scene cuts (run on the full original video)
    print("  Detecting scene cuts...")
    try:
        cut_times = detect_scene_cuts(input_path, threshold=threshold)
        scene_counts = map_cuts_to_segments(cut_times, seg_dur, num_segs)
        print(f"  Found {len(cut_times)} scene cuts")
    except Exception as e:
        print(f"  [warn] Scene detection failed: {e}")
        cut_times = []
        scene_counts = [0] * num_segs

    # Per-segment visual features
    import concurrent.futures

    tasks = [(i, seg_name, frames_base, scene_counts) for i, seg_name in enumerate(seg_dirs)]

    rows = []
    # Limit max_workers to prevent OOM when loading many numpy arrays
    max_workers = min(8, int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_compute_visual, task) for task in tasks]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Visual features"):
            rows.append(future.result())

    rows.sort(key=lambda x: x["segment_index"])

    df = pd.DataFrame(rows)
    csv_path = os.path.join(metadata_dir, f"{video_name}_visual.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Done — visual features saved to {csv_path}")
    return df


if __name__ == "__main__":
    from src.config import load_config
    cfg = load_config()
    run(cfg)
