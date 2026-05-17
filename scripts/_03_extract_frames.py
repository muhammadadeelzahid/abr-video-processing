"""Step 03: Extract frames from original segments for feature extraction."""

import os
import sys
import glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ffmpeg_utils import extract_frames
from tqdm import tqdm


def _extract(args):
    seg_path, base_dir, fps = args
    seg_name = os.path.splitext(os.path.basename(seg_path))[0]
    frame_dir = os.path.join(base_dir, "frames", "original", seg_name)

    if os.path.exists(frame_dir) and len(glob.glob(os.path.join(frame_dir, "*.jpg"))) > 0:
        return

    extract_frames(seg_path, frame_dir, fps=fps)


def run(cfg):
    """Extract frames from each original segment at the configured FPS."""
    base_dir = cfg["output"]["base_dir"]
    fps = cfg["video"]["frame_extraction_fps"]
    seg_dir = os.path.join(base_dir, "segments", "original")

    print("\n" + "=" * 60)
    print("Step 03: Extracting frames from segments")
    print("=" * 60)

    segments = sorted(glob.glob(os.path.join(seg_dir, "seg_*.mp4")))
    if not segments:
        raise FileNotFoundError(f"No segments found in {seg_dir}")

    import concurrent.futures

    tasks = [(seg, base_dir, fps) for seg in segments]

    with concurrent.futures.ProcessPoolExecutor() as executor:
        list(tqdm(executor.map(_extract, tasks), total=len(tasks), desc="Extracting frames"))

    total_frames = sum(
        len(glob.glob(os.path.join(base_dir, "frames", "original", d, "*.jpg")))
        for d in os.listdir(os.path.join(base_dir, "frames", "original"))
    )
    print(f"  Done — {total_frames} frames extracted from {len(segments)} segments")


if __name__ == "__main__":
    from src.config import load_config
    cfg = load_config()
    run(cfg)
