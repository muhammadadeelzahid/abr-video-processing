"""Column definitions for the output metadata CSV."""

# Columns present in the final metadata CSV
SEGMENT_COLS = ["segment_index", "segment_file"]

QUALITY_COLS_PER_RES = ["vmaf", "psnr", "ssim", "size_bytes"]

RESOLUTIONS = ["360p", "480p", "720p", "1080p"]

VISUAL_FEATURE_COLS = [
    "motion_score",
    "spatial_detail_score",
    "edge_density_score",
    "texture_complexity_score",
    "saliency_score",
    "scene_cut_count",
]

OBJECT_TEXT_COLS = [
    "object_score",
    "person_score",
    "face_score",
    "text_score",
]

DERIVED_COLS = [
    "quality_sensitivity",
    "compression_complexity_score",
]


def get_quality_columns():
    """Return list of per-resolution quality columns."""
    cols = []
    for res in RESOLUTIONS:
        for metric in QUALITY_COLS_PER_RES:
            cols.append(f"{metric}_{res}")
    return cols


def get_all_columns():
    """Return the full ordered list of output CSV columns."""
    return (
        SEGMENT_COLS
        + get_quality_columns()
        + VISUAL_FEATURE_COLS
        + OBJECT_TEXT_COLS
        + DERIVED_COLS
    )
