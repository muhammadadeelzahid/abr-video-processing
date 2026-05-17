"""Step 07: Build final metadata CSV by merging all feature CSVs and computing derived features."""

import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.normalization import minmax_normalize, vmaf_normalize, psnr_normalize


def run(cfg):
    """Merge quality + visual + object CSVs, compute derived features, normalize."""
    metadata_dir = cfg["output"]["metadata_dir"]
    video_name = cfg["video"]["name"]

    print("\n" + "=" * 60)
    print("Step 07: Building final metadata")
    print("=" * 60)

    # Load intermediate CSVs
    quality_df = pd.read_csv(os.path.join(metadata_dir, f"{video_name}_quality.csv"))
    visual_df = pd.read_csv(os.path.join(metadata_dir, f"{video_name}_visual.csv"))
    objects_df = pd.read_csv(os.path.join(metadata_dir, f"{video_name}_objects.csv"))

    # Merge on segment_index
    df = quality_df.merge(visual_df, on="segment_index", how="outer")
    df = df.merge(objects_df, on="segment_index", how="outer")
    df = df.sort_values("segment_index").reset_index(drop=True)

    # ── Derived: Quality Sensitivity ──────────────────────────
    # How much VMAF varies across representations (high = content is sensitive to quality)
    vmaf_cols = [c for c in df.columns if c.startswith("vmaf_")]
    if len(vmaf_cols) >= 2:
        vmaf_values = df[vmaf_cols].values
        df["quality_sensitivity"] = np.std(vmaf_values, axis=1)
    else:
        df["quality_sensitivity"] = 0.0

    # ── Derived: Compression Complexity Score ─────────────────
    # Combines spatial detail, edge density, motion, and texture into one score
    complexity_cols = ["spatial_detail_score", "edge_density_score",
                       "motion_score", "texture_complexity_score"]
    existing_cols = [c for c in complexity_cols if c in df.columns]
    if existing_cols:
        # Normalize each component, then average
        normed = pd.DataFrame()
        for col in existing_cols:
            vals = df[col].values
            normed[col] = minmax_normalize(vals)
        df["compression_complexity_score"] = normed.mean(axis=1)
    else:
        df["compression_complexity_score"] = 0.0

    # ── Normalize quality metrics ─────────────────────────────
    for col in df.columns:
        if col.startswith("vmaf_"):
            df[f"{col}_norm"] = df[col].apply(vmaf_normalize)
        elif col.startswith("psnr_"):
            df[f"{col}_norm"] = df[col].apply(psnr_normalize)
        # SSIM is already in [0, 1], no normalization needed

    # ── Normalize visual features across segments ─────────────
    for col in ["motion_score", "spatial_detail_score", "edge_density_score",
                "texture_complexity_score", "saliency_score",
                "object_score", "person_score", "face_score", "text_score",
                "quality_sensitivity"]:
        if col in df.columns:
            df[f"{col}_norm"] = minmax_normalize(df[col].values)

    # Save final CSV
    csv_path = os.path.join(metadata_dir, f"{video_name}_segments.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Done — final metadata: {csv_path}")
    print(f"  Shape: {df.shape[0]} segments × {df.shape[1]} columns")
    print(f"\n  Columns: {list(df.columns)}")

    # Print summary statistics
    print("\n  Summary statistics (raw values):")
    summary_cols = ["motion_score", "spatial_detail_score", "edge_density_score",
                    "texture_complexity_score", "saliency_score", "scene_cut_count",
                    "object_score", "person_score", "face_score", "text_score",
                    "quality_sensitivity", "compression_complexity_score"]
    existing = [c for c in summary_cols if c in df.columns]
    if existing:
        print(df[existing].describe().round(4).to_string())

    return df


if __name__ == "__main__":
    from src.config import load_config
    cfg = load_config()
    run(cfg)
