"""Quality metrics helper — wraps ffmpeg_utils for per-segment quality computation."""

import os
import glob
from src.ffmpeg_utils import compute_vmaf_psnr_ssim, parse_vmaf_log


def compute_segment_quality(distorted_seg, reference_seg, log_path,
                            width=1920, height=1080):
    """Compute VMAF/PSNR/SSIM for a single segment pair.

    Returns dict with keys 'vmaf', 'psnr', 'ssim'.
    """
    compute_vmaf_psnr_ssim(distorted_seg, reference_seg, log_path,
                           width=width, height=height)
    return parse_vmaf_log(log_path)


def get_segment_size(segment_path):
    """Return file size in bytes."""
    return os.path.getsize(segment_path)
