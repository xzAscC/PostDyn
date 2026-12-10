#!/usr/bin/env bash
#SBATCH --job-name=evals
#SBATCH --account=PAS2324
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/evals-%j.out
#SBATCH --error=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/evals-%j.err

# One part of the downstream evaluations of one Pythia model (scripts/run_downstream_evals.py), offline: the
# checkpoints, the tokenizer and the task data must already be in the scratch cache. A job that stops (its time,
# preemption) continues when submitted again. Partition and time come from the sbatch command line; no step
# starts that would end in the last 10 minutes of the job.
# Usage: sbatch -M pitzer --partition=gpu --time=3:00:00 scripts/run_downstream_evals_osc.sh pythia-160m 0/2 [args]
set -euo pipefail
ROOT=/fs/ess/PAS2324/zhu.3944/postdyn_svd
MODEL=$1 PART=$2
shift 2
export HF_HOME=/fs/scratch/PAS2324/zhu.3944/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIMIT=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null || true)     # time left, [d-]hh:mm:ss or mm:ss
SECONDS_LEFT=$(python3 -c "
import sys; t = sys.argv[1]; d, _, t = t.rpartition('-'); p = [int(x) for x in t.split(':')] if t else [0]
while len(p) < 3: p.insert(0, 0)
print(int(d or 0) * 86400 + p[0] * 3600 + p[1] * 60 + p[2])" "$LIMIT")
set +u  # the venv activate script reads unset variables
# shellcheck disable=SC1091
source "$ROOT/venv-lmeval/bin/activate"
set -u
echo "job ${SLURM_JOB_ID:-local} on $(hostname): $MODEL part $PART, ${SECONDS_LEFT} s left"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"
cd "$ROOT/code"
STOP=()
if [ "$SECONDS_LEFT" -gt 1200 ]; then STOP=(--stop-after $((SECONDS_LEFT - 600))); fi
python scripts/run_downstream_evals.py --model "EleutherAI/$MODEL" --part "$PART" \
    --output "$ROOT/results/downstream/$MODEL" "${STOP[@]}" "$@"
echo "=== evals stopped $(date -Is) ==="
