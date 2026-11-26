#!/usr/bin/env bash
#SBATCH --job-name=svd-feat
#SBATCH --account=PAS2324
#SBATCH --partition=preemptible-nextgen
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/feat-%j.out
#SBATCH --error=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/feat-%j.err

# Activations of the top singular components on the four-class corpus (scripts/run_svd_features.py), for all
# cached checkpoints of one model. It needs the bases that run_svd_dynamics_osc.sh wrote to scratch; a
# checkpoint without a basis is skipped, and a job submitted again continues with the checkpoints left.
# Usage (on Ascend): MODEL=EleutherAI/pythia-160m sbatch scripts/run_svd_features_osc.sh [--shard 0/4]
set -euo pipefail

ROOT=/fs/ess/PAS2324/zhu.3944/postdyn_svd
SCRATCH=/fs/scratch/PAS2324/zhu.3944/postdyn_svd
MODEL="${MODEL:-EleutherAI/pythia-160m}"
RUN="${RUN:-$(basename "$MODEL")}"
export HF_HOME=/fs/scratch/PAS2324/zhu.3944/hf HF_HUB_OFFLINE=1
set +u  # the venv activate script reads unset variables
# shellcheck disable=SC1091
source /fs/ess/PAS2324/zhu.3944/postdyn_passk/venv-vllm/bin/activate
set -u

echo "job ${SLURM_JOB_ID:-local} on $(hostname): $MODEL -> $ROOT/results/$RUN-features"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$ROOT/code"
python scripts/run_svd_features.py --model "$MODEL" --basis-dir "$SCRATCH/$RUN/basis" \
    --corpus "$ROOT/corpus/corpus.safetensors" --output "$ROOT/results/$RUN-features" "$@"
echo "=== svd features complete $(date -Is) ==="
