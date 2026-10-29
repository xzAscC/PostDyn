#!/usr/bin/env bash
#SBATCH --job-name=upload
#SBATCH --account=PAS2324
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/ess/PAS2324/zhu.3944/postdyn_sft_logs/upload-%j.out
#SBATCH --error=/fs/ess/PAS2324/zhu.3944/postdyn_sft_logs/upload-%j.err

# Upload every finished weight export of one main run (never a test run) to its public repo,
# named <base model>-<SFT|RL>-<OnPolicy|OffPolicy>, one branch per step. Runs on a Pitzer CPU node.
# Usage: RUN=rlon-qwen3-1.7b-base-full16k REPO=XudongZhu/Qwen3-1.7B-Base-RL-OnPolicy \
#        sbatch train/sft/upload_osc.sh [--steps 1 2 ...]
set -euo pipefail
: "${REPO:?set REPO to the repo of the run, e.g. XudongZhu/Qwen3-1.7B-Base-RL-OnPolicy}"
ROOT=/fs/ess/PAS2324/zhu.3944/postdyn_sft
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export PYTHONPATH="$HOME/Documents/PostDyn/train"
VERL=/fs/ess/PAS2324/zhu.3944/verl

"$VERL/.venv/bin/python" -m sft.upload --export-dir "$ROOT/ckpt/$RUN/exports" --repo "$REPO" "$@"

echo "=== upload done $(date -Is) ==="
