"""Step 01: Encode the source video into multiple resolution/bitrate representations."""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ffmpeg_utils import encode_representation
from tqdm import tqdm


def _encode(args):
    rep, input_path, base_dir, seg_dur = args
    label = rep["label"]
    output_path = os.path.join(base_dir, "encoded", f"{label}.mp4")
    if os.path.exists(output_path):
        return f"  [skip] {label} already exists"
    
    encode_representation(
        input_path=input_path,
        output_path=output_path,
        width=rep["width"],
        height=rep["height"],
        bitrate=rep["bitrate"],
        seg_duration=seg_dur,
    )
    return f"  Encoded {label}"


def run(cfg):
    """Encode video at each representation defined in config."""
    input_path = cfg["video"]["input_path"]
    base_dir = cfg["output"]["base_dir"]
    seg_dur = cfg["video"]["segment_duration"]

    print("\n" + "=" * 60)
    print("Step 01: Encoding video representations")
    print("=" * 60)

    import concurrent.futures

    tasks = [(rep, input_path, base_dir, seg_dur) for rep in cfg["representations"]]

    with concurrent.futures.ProcessPoolExecutor() as executor:
        futures = [executor.submit(_encode, task) for task in tasks]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Encoding"):
            print(future.result())

    print("  Done — encoded files in:", os.path.join(base_dir, "encoded"))


if __name__ == "__main__":
    from src.config import load_config
    cfg = load_config()
    run(cfg)
