#!/bin/bash
#SBATCH --job-name=abr_pipeline
#SBATCH --output=abr_pipeline_%j.out
#SBATCH --time=10:00:00
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G

# Load required modules
module load python/3.11.8 ffmpeg/7.0.2 cuda/12.2.2

# Activate the virtual environment
source /home/adeel/projects/def-ekram/adeel/abr/.venv/bin/activate

# Execute the pipeline script
# By default, this will auto-detect the video in the input/ folder
python scripts/run_pipeline.py --config config/default.yaml
