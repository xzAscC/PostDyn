#!/usr/bin/env bash
#SBATCH --job-name=svd-dyn
#SBATCH --account=PAS2324
#SBATCH --partition=preemptible-nextgen
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/svd-%j.out
#SBATCH --error=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/svd-%j.err

# Singular-component dynamics over all cached checkpoints of one model, or over one chain of a chains file
# (scripts/run_svd_dynamics.py). A job cut off by its limit or preempted continues when submitted again:
# finished steps are skipped. The checkpoints come from the scratch Hugging Face cache, filled by the download
# jobs (download_pythia_osc.sh, download_revisions_osc.sh).
# Usage (on Ascend): MODEL=EleutherAI/pythia-160m sbatch scripts/run_svd_dynamics_osc.sh [--shard 0/6]
#        CHAIN="configs/olmo3_7b_chains.json sft" RUN=olmo3-7b-sft sbatch --mem=96G scripts/run_svd_dynamics_osc.sh \
#            --dtype float32 --hold cpu --no-basis
#        RUN=<name> picks the result folder (default: the model's name).
set -euo pipefail

ROOT=/fs/ess/PAS2324/zhu.3944/postdyn_svd
SCRATCH=/fs/scratch/PAS2324/zhu.3944/postdyn_svd
MODEL="${MODEL:-EleutherAI/pythia-160m}"
RUN="${RUN:-$(basename "$MODEL")}"
export HF_HOME=/fs/scratch/PAS2324/zhu.3944/hf HF_HUB_OFFLINE=1
set +u  # the venv activate script reads unset variables
# torch 2.9 with scipy and safetensors; the repo's own environment is not installed on OSC
# shellcheck disable=SC1091
source /fs/ess/PAS2324/zhu.3944/postdyn_passk/venv-vllm/bin/activate
set -u

# shellcheck disable=SC2206  # CHAIN is "<config> <name>": two words
SOURCE=(--model "$MODEL")
[ -n "${CHAIN:-}" ] && SOURCE=(--chain $CHAIN)
echo "job ${SLURM_JOB_ID:-local} on $(hostname): ${SOURCE[*]} -> $ROOT/results/$RUN"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU: run with --device cpu"
cd "$ROOT/code"
python scripts/run_svd_dynamics.py "${SOURCE[@]}" --output "$ROOT/results/$RUN" \
    --basis-dir "$SCRATCH/$RUN/basis" "$@"
echo "=== svd dynamics complete $(date -Is) ==="
