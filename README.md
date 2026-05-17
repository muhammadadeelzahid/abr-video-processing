# Semantic ABR Feature Extraction Pipeline

An end-to-end Python framework designed to analyze video content for Adaptive Bitrate (ABR) streaming research. 

This pipeline takes a raw source video and systematically breaks it down into segments, encodes them at various resolutions, and extracts **48 distinct features** ranging from low-level quality metrics (VMAF, PSNR) to high-level semantic context (AI-driven object, face, and text detection). The resulting metadata provides a rich dataset that can be used to train machine learning models for smart, content-aware ABR logic.

## Features

- **Multi-Resolution Encoding**: Automatically detects source orientation/resolution and generates a dynamic ABR encoding ladder (e.g., 360p, 480p, 720p, 1080p).
- **Deterministic Segmentation**: Forces keyframes to ensure perfectly aligned video segments across all representations.
- **Quality Metrics**: Computes VMAF, PSNR, and SSIM against the uncompressed original segments.
- **Visual Features**: Uses OpenCV to compute motion magnitude, spatial detail, edge density, and texture complexity.
- **Semantic/AI Features**: 
  - **YOLOv8**: Detects human presence and total objects.
  - **EasyOCR**: Detects readable text overlays.
  - **Haar Cascades**: Detects prominent faces.
- **HPC Ready**: Fully parallelized across multi-core CPUs via `concurrent.futures` and accelerated by GPU batch-inference. Designed to run on Slurm clusters.

## Prerequisites

Ensure you have the following installed (or available via `module load` on your cluster):
- Python 3.11+
- FFmpeg 7.0+
- CUDA Toolkit 12.1+ (for GPU acceleration)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/muhammadadeelzahid/abr-video-processing.git
   cd abr-video-processing
   ```

2. Create and activate a Python virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   *Note: If you run into PyTorch GPU issues, ensure you pull torch from the official CUDA wheel index: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`*

## Configuration

The pipeline behavior is controlled by `config/default.yaml`.
You can adjust:
- The segment duration (default: `2` seconds).
- Frame extraction rate (default: `2` FPS).
- The ABR representation ladder (resolutions and bitrates).
- Scene detection thresholds.

## Usage

### Running Locally
Place a `.mp4` video in the `input/` directory, then run:
```bash
python scripts/run_pipeline.py --config config/default.yaml
```
*(You can also explicitly pass a video: `python scripts/run_pipeline.py --video input/my_video.mp4`)*

### Running on a Slurm Cluster (HPC)
The repository includes a ready-to-use Slurm script (`run_pipeline.slurm`) optimized for full CPU saturation and GPU batching.

1. Edit the environment activation path in `run_pipeline.slurm` if necessary.
2. Submit the job:
   ```bash
   sbatch run_pipeline.slurm
   ```
3. Monitor the output logs:
   ```bash
   tail -f abr_pipeline_<job_id>.out
   ```

## Outputs

The pipeline dynamically cleans and populates the `output/` directory.

- `output/encoded/`: The full-length ABR encoded representations.
- `output/segments/`: The chunked video segments for each representation.
- `output/frames/`: Extracted frames from the original segments for visual analysis.
- `output/vmaf_logs/`: Raw FFmpeg VMAF JSON dumps.
- **`output/metadata/`**: The final CSV datasets containing the 48 extracted features. The `[video_name]_segments.csv` file contains the fully merged and MinMax-normalized ML-ready dataset.
