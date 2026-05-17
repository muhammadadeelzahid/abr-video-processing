"""Run the full Semantic ABR feature extraction pipeline."""

import argparse
import sys
import os
import glob
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import load_config


def find_video(cfg):
    """Find the input video: CLI arg > config path > first .mp4 in input/."""
    config_path = cfg["video"]["input_path"]
    if os.path.isfile(config_path):
        return config_path

    # Auto-detect: look for any .mp4 in input/
    project_root = cfg["_project_root"]
    input_dir = os.path.join(project_root, "input")
    if os.path.isdir(input_dir):
        videos = sorted(glob.glob(os.path.join(input_dir, "*.mp4")))
        if videos:
            return videos[0]

    print(f"ERROR: No video found at '{config_path}' and no .mp4 files in input/")
    print("Usage: python scripts/run_pipeline.py --video path/to/video.mp4")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Semantic ABR Feature Extraction Pipeline"
    )
    parser.add_argument(
        "--video", default=None,
        help="Path to input video (overrides config). Auto-detects from input/ if omitted."
    )
    parser.add_argument(
        "--config", default="config/default.yaml",
        help="Path to YAML config file (default: config/default.yaml)"
    )
    parser.add_argument(
        "--skip-quality", action="store_true",
        help="Skip VMAF/PSNR/SSIM computation (useful if FFmpeg lacks libvmaf)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Override video path from CLI
    if args.video:
        video_path = os.path.abspath(args.video)
        cfg["video"]["input_path"] = video_path
        cfg["video"]["name"] = os.path.splitext(os.path.basename(video_path))[0]
    else:
        video_path = find_video(cfg)
        cfg["video"]["input_path"] = video_path
        cfg["video"]["name"] = os.path.splitext(os.path.basename(video_path))[0]

    # Auto-detect input resolution and filter representations
    from src.ffmpeg_utils import get_video_resolution
    orig_w, orig_h = get_video_resolution(cfg["video"]["input_path"])
    cfg["video"]["width"] = orig_w
    cfg["video"]["height"] = orig_h

    is_vertical = orig_h > orig_w

    # If the video is vertical, swap the representation width/height to match portrait mode
    if is_vertical:
        for r in cfg["representations"]:
            if r["width"] > r["height"]:
                r["width"], r["height"] = r["height"], r["width"]

    # Keep only representations with dimensions <= original
    # Use the max dimension (longest edge) to filter reliably for both orientations
    orig_long = max(orig_w, orig_h)
    cfg["representations"] = [
        r for r in cfg["representations"] if max(r["width"], r["height"]) <= orig_long
    ]
    if not cfg["representations"]:
        print(f"WARNING: No representations fit within {orig_w}x{orig_h}. Using original resolution only.")
        cfg["representations"] = [{"label": f"{orig_long}p", "width": orig_w, "height": orig_h, "bitrate": "6000k"}]

    # Set VMAF reference resolution to match original video
    cfg["quality"]["reference_resolution"] = [orig_w, orig_h]

    print("=" * 60)
    print("  Semantic ABR Feature Extraction Pipeline")
    print("=" * 60)
    print(f"  Video:            {cfg['video']['name']}")
    print(f"  Input:            {cfg['video']['input_path']}")
    print(f"  Resolution:       {orig_w}x{orig_h}")
    print(f"  Segment duration: {cfg['video']['segment_duration']}s")
    print(f"  Representations:  {[r['label'] for r in cfg['representations']]}")
    print(f"  Output:           {cfg['output']['base_dir']}")
    print(f"  Metadata:         {cfg['output']['metadata_dir']}")
    print("=" * 60)

    start = time.time()

    # Import step modules
    from scripts import (
        _01_encode_video,
        _02_segment_video,
        _03_extract_frames,
        _04_compute_quality_metrics,
        _05_compute_visual_features,
        _06_compute_object_text_features,
        _07_build_metadata,
    )

    _01_encode_video.run(cfg)
    _02_segment_video.run(cfg)
    _03_extract_frames.run(cfg)

    if not args.skip_quality:
        _04_compute_quality_metrics.run(cfg)
    else:
        print("\n  [skip] Quality metrics (--skip-quality flag)")

    _05_compute_visual_features.run(cfg)
    _06_compute_object_text_features.run(cfg)
    _07_build_metadata.run(cfg)

    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"  Final metadata: {cfg['output']['metadata_dir']}/{cfg['video']['name']}_segments.csv")
    print("=" * 60)


if __name__ == "__main__":
    main()

