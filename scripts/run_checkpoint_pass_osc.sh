#!/usr/bin/env bash
#SBATCH --job-name=pass
#SBATCH --account=PAS2324
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/pass-%j.out
#SBATCH --error=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/pass-%j.err

# One chain through scripts/run_checkpoint_pass.py: svd, shares, weights and loss at each checkpoint, which then
# leaves the scratch cache. A job that stops (its time, a missing download, preemption) continues when submitted
# again. Partition, time and memory come from the sbatch command line (scripts/drive_pass_osc.py).
# Usage: sbatch -M ascend --partition=preemptible-nextgen --time=2:00:00 --mem=64G \
#            scripts/run_checkpoint_pass_osc.sh <config> <chain> <run> [run_checkpoint_pass.py args]
set -euo pipefail
ROOT=/fs/ess/PAS2324/zhu.3944/postdyn_svd
CONFIG=$1 CHAIN=$2 RUN=$3
shift 3
export HF_HOME=/fs/scratch/PAS2324/zhu.3944/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
set +u  # the venv activate script reads unset variables
# shellcheck disable=SC1091
source /fs/ess/PAS2324/zhu.3944/postdyn_passk/venv-vllm/bin/activate
set -u
echo "job ${SLURM_JOB_ID:-local} on $(hostname): $CONFIG $CHAIN -> $ROOT/results/$RUN"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"
cd "$ROOT/code"
python scripts/run_checkpoint_pass.py --config "$CONFIG" --chain "$CHAIN" --output "$ROOT/results/$RUN" \
    --keep "$ROOT/results/pass-keep.txt" "$@"
echo "=== pass stopped $(date -Is) ==="
