#!/usr/bin/env bash
#SBATCH --job-name=ckpt-dl
#SBATCH --account=PAS2324
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/dl-%j.out
#SBATCH --error=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/dl-%j.err

# Download the revisions of a list file ("<repo> <revision>" per line) into the scratch Hugging Face cache.
# It runs apart from the analysis jobs. A job cut off by its limit continues when submitted again.
# Usage (on Cardinal): sbatch scripts/download_revisions_osc.sh configs/olmo3_7b_revisions.txt
set -euo pipefail
ROOT=/fs/ess/PAS2324/zhu.3944/postdyn_svd
export HF_HOME=/fs/scratch/PAS2324/zhu.3944/hf
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export HF_USE_TOKEN=1
export UV_CACHE_DIR=/fs/scratch/PAS2324/zhu.3944/cache/uv
cd "$ROOT/code"
"$HOME/.local/bin/uv" run --no-project --with huggingface_hub python scripts/download_revisions.py "$1"
echo "=== downloads complete $(date -Is) ==="
