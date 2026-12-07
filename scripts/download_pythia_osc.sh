#!/usr/bin/env bash
#SBATCH --job-name=pythia-dl
#SBATCH --account=PAS2324
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/dl-%j.out
#SBATCH --error=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/dl-%j.err

# Download every step checkpoint of the Pythia models into the scratch Hugging Face cache, early steps
# first. It runs apart from the analysis jobs, which read whatever checkpoints are already there.
# A job cut off by its limit continues when submitted again: cached files are skipped.
# Usage: sbatch scripts/download_pythia_osc.sh [repo ...]   (default: pythia-160m, then pythia-70m)
set -euo pipefail
ROOT=/fs/ess/PAS2324/zhu.3944/postdyn_svd
export HF_HOME=/fs/scratch/PAS2324/zhu.3944/hf
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export HF_USE_TOKEN=1
export UV_CACHE_DIR=/fs/scratch/PAS2324/zhu.3944/cache/uv
cd "$ROOT/code"
for repo in "${@:-EleutherAI/pythia-160m EleutherAI/pythia-70m}"; do
    for r in $repo; do
        "$HOME/.local/bin/uv" run --no-project --with huggingface_hub python scripts/download_pythia_checkpoints.py "$r"
    done
done
echo "=== downloads complete $(date -Is) ==="
