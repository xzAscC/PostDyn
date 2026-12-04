#!/usr/bin/env bash
#SBATCH --job-name=upd-share
#SBATCH --account=PAS2324
#SBATCH --partition=preemptible-nextgen
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/share-%j.out
#SBATCH --error=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/share-%j.err

# Update shares along chains of cached checkpoints (scripts/run_update_shares.py). A segment whose record
# exists is skipped and a checkpoint that is not downloaded yet ends its chain, so the job can be submitted
# again while the download job is still running.
# Usage (on Ascend): sbatch scripts/run_update_shares_osc.sh configs/olmo3_7b_chains.json olmo3-7b [--chains stage1]
set -euo pipefail

ROOT=/fs/ess/PAS2324/zhu.3944/postdyn_svd
CONFIG=$1
RUN=$2
shift 2
export HF_HOME=/fs/scratch/PAS2324/zhu.3944/hf HF_HUB_OFFLINE=1
set +u  # the venv activate script reads unset variables
# shellcheck disable=SC1091
source /fs/ess/PAS2324/zhu.3944/postdyn_passk/venv-vllm/bin/activate
set -u

echo "job ${SLURM_JOB_ID:-local} on $(hostname): $CONFIG -> $ROOT/results/$RUN-shares"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"
cd "$ROOT/code"
python scripts/run_update_shares.py --config "$CONFIG" --output "$ROOT/results/$RUN-shares" "$@"
echo "=== update shares complete $(date -Is) ==="
