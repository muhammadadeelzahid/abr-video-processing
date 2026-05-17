"""FFmpeg subprocess wrappers for encoding, segmenting, frame extraction, and quality metrics."""

import subprocess
import os
import json
import numpy as np


def get_video_duration(input_path):
    """Get video duration in seconds using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        input_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def get_video_resolution(input_path):
    """Get video width and height using ffprobe.

    Returns
    -------
    tuple of (int, int)
        (width, height)
    """
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0:s=x",
        input_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    w, h = result.stdout.strip().split("x")
    return int(w), int(h)


def get_video_fps(input_path):
    """Get video frame rate using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1",
        input_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    rate_str = result.stdout.strip()
    if "/" in rate_str:
        num, den = rate_str.split("/")
        return float(num) / float(den)
    return float(rate_str)


def encode_representation(input_path, output_path, width, height, bitrate, seg_duration, fps=None):
    """Encode video to a specific resolution/bitrate with forced keyframes.

    Parameters
    ----------
    input_path : str
        Path to the source video.
    output_path : str
        Path for the encoded output.
    width, height : int
        Target resolution.
    bitrate : str
        Target bitrate (e.g. '800k', '2M').
    seg_duration : float
        Segment duration in seconds — used to place keyframes.
    fps : float, optional
        Source FPS. If None, will be probed from input.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if fps is None:
        fps = get_video_fps(input_path)

    keyint = int(seg_duration * fps)

    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vf", f"scale={width}:{height}",
        "-c:v", "libx264", "-b:v", bitrate, "-preset", "medium",
        "-force_key_frames", f"expr:gte(t,n_forced*{seg_duration})",
        "-x264opts", f"keyint={keyint}:min-keyint={keyint}:scenecut=0",
        "-an", output_path
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def segment_video(input_path, output_dir, seg_duration):
    """Split video into fixed-duration segments using stream copy.

    Parameters
    ----------
    input_path : str
        Path to an encoded video with aligned keyframes.
    output_dir : str
        Directory to write seg_0000.mp4, seg_0001.mp4, etc.
    seg_duration : float
        Target segment duration in seconds.
    """
    os.makedirs(output_dir, exist_ok=True)
    pattern = os.path.join(output_dir, "seg_%04d.mp4")
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-c", "copy", "-f", "segment",
        "-segment_time", str(seg_duration),
        "-reset_timestamps", "1", pattern
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def extract_frames(segment_path, output_dir, fps=2):
    """Extract frames from a video/segment at a given FPS.

    Parameters
    ----------
    segment_path : str
        Path to the input video or segment.
    output_dir : str
        Directory to write frame_001.jpg, frame_002.jpg, etc.
    fps : int
        Frames per second to extract.
    """
    os.makedirs(output_dir, exist_ok=True)
    pattern = os.path.join(output_dir, "frame_%03d.jpg")
    cmd = [
        "ffmpeg", "-y", "-i", segment_path,
        "-vf", f"fps={fps}", "-q:v", "2", pattern
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def compute_vmaf_psnr_ssim(distorted_path, reference_path, log_path,
                            width=1920, height=1080):
    """Compute VMAF, PSNR, SSIM between distorted and reference video segments.

    Uses libvmaf for VMAF + SSIM, and FFmpeg's native psnr filter for PSNR
    (since FFmpeg 7.0's libvmaf doesn't output psnr_y in the JSON log).

    Both inputs are scaled to the same resolution before comparison.

    Parameters
    ----------
    distorted_path : str
        Path to the distorted (lower quality) segment.
    reference_path : str
        Path to the reference (original quality) segment.
    log_path : str
        Path to write the libvmaf JSON log.
    width, height : int
        Resolution to scale both inputs to before comparison.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    # Step 1: Compute VMAF + SSIM via libvmaf
    filter_str = (
        f"[0:v]scale={width}:{height}:flags=bicubic[dist];"
        f"[1:v]scale={width}:{height}:flags=bicubic[ref];"
        f"[dist][ref]libvmaf=log_fmt=json:log_path={log_path}"
        f":feature=name=float_ssim"
        f":shortest=1:repeatlast=0"
    )
    cmd = [
        "ffmpeg", "-y",
        "-i", distorted_path, "-i", reference_path,
        "-lavfi", filter_str, "-f", "null", "-"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg VMAF failed (exit {result.returncode}):\n{result.stderr[-500:]}"
        )

    # Step 2: Compute PSNR via FFmpeg's native psnr filter
    psnr_filter = (
        f"[0:v]scale={width}:{height}:flags=bicubic[dist];"
        f"[1:v]scale={width}:{height}:flags=bicubic[ref];"
        f"[dist][ref]psnr=shortest=1"
    )
    cmd_psnr = [
        "ffmpeg", "-y",
        "-i", distorted_path, "-i", reference_path,
        "-lavfi", psnr_filter, "-f", "null", "-"
    ]
    result_psnr = subprocess.run(cmd_psnr, capture_output=True, text=True)
    # Parse average PSNR from stderr (format: "PSNR ... average:XX.XX ...")
    psnr_avg = 0.0
    import re
    match = re.search(r"average:(\d+\.?\d*)", result_psnr.stderr)
    if match:
        psnr_avg = float(match.group(1))

    # Write PSNR into the VMAF log so parse_vmaf_log can read it
    with open(log_path) as f:
        data = json.load(f)
    data["_psnr_avg"] = psnr_avg
    with open(log_path, "w") as f:
        json.dump(data, f, indent=2)


def parse_vmaf_log(log_path):
    """Parse a libvmaf JSON log and return mean VMAF, PSNR, SSIM.

    VMAF and SSIM come from libvmaf per-frame metrics.
    PSNR comes from the _psnr_avg field added by compute_vmaf_psnr_ssim.

    Returns
    -------
    dict
        Keys: 'vmaf', 'psnr', 'ssim' with float values.
    """
    with open(log_path) as f:
        data = json.load(f)
    frames = data["frames"]

    vmaf_vals, ssim_vals = [], []
    for fr in frames:
        m = fr["metrics"]
        vmaf_vals.append(m.get("vmaf", 0.0))
        ssim_vals.append(m.get("float_ssim", 0.0))

    psnr_avg = data.get("_psnr_avg", 0.0)

    return {
        "vmaf": float(np.mean(vmaf_vals)),
        "psnr": float(psnr_avg),
        "ssim": float(np.mean(ssim_vals)),
    }
