#!/usr/bin/env bash
#SBATCH --job-name=evals
#SBATCH --account=PAS2324
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/evals-%j.out
#SBATCH --error=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/evals-%j.err

# Parts of the downstream evaluations of one Pythia model (scripts/run_downstream_evals.py), offline: the
# checkpoints, the tokenizer and the task data must already be in the scratch cache. Most of a step is CPU work
# in lm-eval (a 14m step takes 125 s on a Pitzer V100 node, a 410m step 346 s), so several parts, given as a
# comma-separated list, run side by side on the one GPU. A job that stops (its time, preemption) continues when
# submitted again. Partition and time come from the sbatch command line; no step starts that would end in the
# last 10 minutes of the job.
# Usage: sbatch -M pitzer --partition=gpu --time=3:00:00 scripts/run_downstream_evals_osc.sh pythia-70m 0/4,1/4 [args]
# (at most two parts on a 16 GB V100: with three, each gets 4.99 GiB and a batch of 16 needs 5.05 GiB)
set -euo pipefail
ROOT=/fs/ess/PAS2324/zhu.3944/postdyn_svd
MODEL=$1 PARTS=$2
shift 2
export HF_HOME=/fs/scratch/PAS2324/zhu.3944/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# datasets 3.x cannot read what datasets 4.x (the project's env) caches: lm-eval's task data has its own cache
export HF_DATASETS_CACHE=/fs/scratch/PAS2324/zhu.3944/hf/datasets-lmeval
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
echo "job ${SLURM_JOB_ID:-local} on $(hostname): $MODEL parts $PARTS, ${SECONDS_LEFT} s left"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"
cd "$ROOT/code"
STOP=()
if [ "$SECONDS_LEFT" -gt 1200 ]; then STOP=(--stop-after $((SECONDS_LEFT - 600))); fi
IFS=, read -r -a PART_LIST <<< "$PARTS"
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / ${#PART_LIST[@]} > 0 ? ${SLURM_CPUS_PER_TASK:-16} / ${#PART_LIST[@]} : 1 ))
SHARE=()      # the parts share the GPU's memory: each caps its own (a 3.9 GB batch of 3 processes ran out of 16 GB)
if [ "${#PART_LIST[@]}" -gt 1 ]; then SHARE=(--memory-fraction "$(python3 -c "print(0.95 / ${#PART_LIST[@]})")"); fi
PIDS=()
for PART in "${PART_LIST[@]}"; do
    python scripts/run_downstream_evals.py --model "EleutherAI/$MODEL" --part "$PART" \
        --output "$ROOT/results/downstream/$MODEL" "${STOP[@]}" "${SHARE[@]}" "$@" &
    PIDS+=($!)
done
STATUS=0
for PID in "${PIDS[@]}"; do wait "$PID" || STATUS=1; done
echo "=== evals stopped $(date -Is), status $STATUS ==="
exit "$STATUS"
