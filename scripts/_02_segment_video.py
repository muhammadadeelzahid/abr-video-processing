"""Step 02: Segment encoded videos into fixed-duration chunks."""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ffmpeg_utils import segment_video, encode_representation, get_video_fps
from tqdm import tqdm
import subprocess


def _segment(args):
    rep, base_dir, seg_dur = args
    label = rep["label"]
    encoded_path = os.path.join(base_dir, "encoded", f"{label}.mp4")
    seg_dir = os.path.join(base_dir, "segments", label)

    if os.path.exists(seg_dir) and len(os.listdir(seg_dir)) > 0:
        return f"  [skip] {label} segments already exist"

    segment_video(encoded_path, seg_dir, seg_dur)
    return f"  Segmented {label}"


def run(cfg):
    """Segment each encoded representation + the original video."""
    base_dir = cfg["output"]["base_dir"]
    seg_dur = cfg["video"]["segment_duration"]
    input_path = cfg["video"]["input_path"]

    print("\n" + "=" * 60)
    print("Step 02: Segmenting videos")
    print("=" * 60)

    # First, re-encode the original with forced keyframes at segment boundaries
    # This ensures all representations have aligned keyframes for proper segmentation
    original_encoded = os.path.join(base_dir, "encoded", "original.mp4")
    if not os.path.exists(original_encoded):
        print("  Re-encoding original with aligned keyframes...")
        fps = get_video_fps(input_path)
        keyint = int(seg_dur * fps)
        os.makedirs(os.path.dirname(original_encoded), exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-i", input_path,
            "-c:v", "libx264", "-crf", "0", "-preset", "medium",
            "-force_key_frames", f"expr:gte(t,n_forced*{seg_dur})",
            "-x264opts", f"keyint={keyint}:min-keyint={keyint}:scenecut=0",
            "-an", original_encoded
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    # Segment the original video (from the keyframe-aligned version)
    original_seg_dir = os.path.join(base_dir, "segments", "original")
    if not os.path.exists(original_seg_dir) or len(os.listdir(original_seg_dir)) == 0:
        print("  Segmenting original video")
        segment_video(original_encoded, original_seg_dir, seg_dur)
    else:
        print("  [skip] Original segments already exist")

    # Segment each encoded representation
    import concurrent.futures

    tasks = [(rep, base_dir, seg_dur) for rep in cfg["representations"]]

    with concurrent.futures.ProcessPoolExecutor() as executor:
        futures = [executor.submit(_segment, task) for task in tasks]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Segmenting"):
            print(future.result())

    # Count segments
    num_segs = len([f for f in os.listdir(original_seg_dir) if f.endswith(".mp4")])
    print(f"  Done — {num_segs} segments per representation")
    return num_segs


if __name__ == "__main__":
    from src.config import load_config
    cfg = load_config()
    run(cfg)
