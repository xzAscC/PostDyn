#!/usr/bin/env bash
#SBATCH --job-name=upload
#SBATCH --account=PAS2324
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/scratch/PAS2324/zhu.3944/postdyn_sft/logs/upload-%j.out
#SBATCH --error=/fs/scratch/PAS2324/zhu.3944/postdyn_sft/logs/upload-%j.err

# Upload every finished weight export of one run to the public repo xzAscC/PostDyn-<run>,
# one branch per step. Runs on a Pitzer CPU node.
# Usage: RUN=soff-qwen3-1.7b-base-test-r4 sbatch train/sft/upload_osc.sh [--steps 1 2 ...]
set -euo pipefail
ROOT=/fs/scratch/PAS2324/zhu.3944/postdyn_sft
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export PYTHONPATH="$HOME/Documents/PostDyn/train"
VERL=/fs/ess/PAS2324/zhu.3944/verl

"$VERL/.venv/bin/python" -m sft.upload --export-dir "$ROOT/ckpt/$RUN/exports" --repo "xzAscC/PostDyn-$RUN" "$@"

echo "=== upload done $(date -Is) ==="
