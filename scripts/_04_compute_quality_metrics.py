"""Step 04: Compute quality metrics (VMAF, PSNR, SSIM) and segment sizes."""

import os
import sys
import glob
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.quality_metrics import compute_segment_quality, get_segment_size
from tqdm import tqdm


def _compute_seg(args):
    seg_idx, cfg, base_dir, orig_seg_dir, ref_w, ref_h = args
    seg_name = f"seg_{seg_idx:04d}.mp4"
    row = {"segment_index": seg_idx, "segment_file": seg_name}
    ref_seg = os.path.join(orig_seg_dir, seg_name)

    for rep in cfg["representations"]:
        label = rep["label"]
        dist_seg = os.path.join(base_dir, "segments", label, seg_name)

        if os.path.exists(dist_seg):
            row[f"size_bytes_{label}"] = get_segment_size(dist_seg)
        else:
            row[f"size_bytes_{label}"] = 0

        log_path = os.path.join(base_dir, "vmaf_logs", label, f"seg_{seg_idx:04d}.json")

        if os.path.exists(log_path):
            from src.ffmpeg_utils import parse_vmaf_log
            metrics = parse_vmaf_log(log_path)
        else:
            try:
                metrics = compute_segment_quality(
                    dist_seg, ref_seg, log_path,
                    width=ref_w, height=ref_h
                )
            except Exception as e:
                print(f"    [warn] Quality metrics failed for {label}/seg_{seg_idx:04d}: {e}")
                metrics = {"vmaf": 0.0, "psnr": 0.0, "ssim": 0.0}

        row[f"vmaf_{label}"] = metrics["vmaf"]
        row[f"psnr_{label}"] = metrics["psnr"]
        row[f"ssim_{label}"] = metrics["ssim"]
    return row


def run(cfg):
    """Compute VMAF/PSNR/SSIM for each segment at each resolution vs. original."""
    base_dir = cfg["output"]["base_dir"]
    metadata_dir = cfg["output"]["metadata_dir"]
    ref_w, ref_h = cfg["quality"]["reference_resolution"]
    video_name = cfg["video"]["name"]

    print("\n" + "=" * 60)
    print("Step 04: Computing quality metrics (VMAF, PSNR, SSIM)")
    print("=" * 60)

    os.makedirs(metadata_dir, exist_ok=True)

    # Get list of original segments
    orig_seg_dir = os.path.join(base_dir, "segments", "original")
    orig_segments = sorted(glob.glob(os.path.join(orig_seg_dir, "seg_*.mp4")))
    num_segs = len(orig_segments)

    import concurrent.futures

    tasks = [(i, cfg, base_dir, orig_seg_dir, ref_w, ref_h) for i in range(num_segs)]

    rows = []
    # Limit max_workers to prevent OOM (libvmaf is highly memory intensive)
    max_workers = min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_compute_seg, task) for task in tasks]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Quality metrics"):
            rows.append(future.result())

    rows.sort(key=lambda x: x["segment_index"])

    df = pd.DataFrame(rows)
    csv_path = os.path.join(metadata_dir, f"{video_name}_quality.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Done — quality metrics saved to {csv_path}")
    return df


if __name__ == "__main__":
    from src.config import load_config
    cfg = load_config()
    run(cfg)
