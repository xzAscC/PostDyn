#!/usr/bin/env bash
#SBATCH --job-name=sft-data
#SBATCH --account=PAS2324
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --mem=64G
#SBATCH --output=logs/sft_data/slurm-%j.out
#SBATCH --error=logs/sft_data/slurm-%j.err

# Usage (Pitzer CPU): sbatch scripts/prepare_sft_data_osc.sh [--run-name ...]
set -euo pipefail
cd "$HOME/Documents/PostDyn"

SCRATCH=/fs/scratch/PAS2324/zhu.3944
export HF_HOME="${POSTDYN_HF_HOME:-$SCRATCH/hf}"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
mkdir -p logs/sft_data

uv run python scripts/prepare_sft_data.py "$@"

echo "=== sft data complete $(date -Is) ==="
