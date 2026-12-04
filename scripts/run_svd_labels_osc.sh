#!/usr/bin/env bash
#SBATCH --job-name=svd-label
#SBATCH --account=PAS2324
#SBATCH --partition=preemptible-nextgen
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/label-%j.out
#SBATCH --error=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/label-%j.err

# Text labels and detection scores for sampled features (scripts/run_svd_labels.py), written by Qwen3-14B on
# vLLM. A checkpoint whose labels exist is skipped, so a job submitted again continues.
# Usage (on Ascend): STEPS=143000 sbatch scripts/run_svd_labels_osc.sh [--per-part 200]
set -euo pipefail

ROOT=/fs/ess/PAS2324/zhu.3944/postdyn_svd
SCRATCH=/fs/scratch/PAS2324/zhu.3944/postdyn_svd
HUB=/fs/scratch/PAS2324/zhu.3944/hf/hub
MODEL="${MODEL:-EleutherAI/pythia-160m}"
RUN="${RUN:-$(basename "$MODEL")}"
LABELER="${LABELER:-$(echo "$HUB"/models--Qwen--Qwen3-14B/snapshots/*)}"
export HF_HOME=/fs/scratch/PAS2324/zhu.3944/hf HF_HUB_OFFLINE=1
# flashinfer's sampler is compiled at run time and needs cuRAND headers that OSC's CUDA lacks.
export VLLM_USE_FLASHINFER_SAMPLER=0 CC=gcc CXX=g++
unset ROCR_VISIBLE_DEVICES
set +u  # the venv activate script reads unset variables
# shellcheck disable=SC1091
source /fs/ess/PAS2324/zhu.3944/postdyn_passk/venv-vllm/bin/activate
set -u

echo "job ${SLURM_JOB_ID:-local} on $(hostname): labels of $MODEL at steps ${STEPS:?set STEPS} by $LABELER"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$ROOT/code"
python scripts/run_svd_labels.py --model "$MODEL" --features "$ROOT/results/$RUN-features" \
    --basis-dir "$SCRATCH/$RUN/basis" --corpus "$ROOT/corpus/corpus.safetensors" --labeler "$LABELER" \
    --steps "$STEPS" --output "$ROOT/results/$RUN-labels" "$@"
echo "=== svd labels complete $(date -Is) ==="
