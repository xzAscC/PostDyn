#!/usr/bin/env bash
#SBATCH --account=PAS2324
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/%x-%j.out
#SBATCH --error=/fs/ess/PAS2324/zhu.3944/postdyn_svd/logs/%x-%j.err

# Evaluate one OLMo checkpoint on a group of OLMES tasks with vLLM, on all GPUs of the job (tensor parallel).
# drive_olmo_evals_osc.py submits it with the partition, GPUs, time and name:
#   sbatch ... scripts/run_olmo_evals_osc.sh <repo> <revision> <out> <max_length> <task>...
# <out> is the folder of one model, revision and group, so no job writes another model's files. A file DONE in it
# marks the end. A job cut off (time limit, preemption) resumes when submitted again: OLMES skips the tasks whose
# predictions and metrics are there. The checkpoint must be in the cache; the task data is read offline unless
# OLMOEV_ONLINE=1 (the first run, which fills the datasets cache). OLMOEV_LIMIT=n: n instances per task (a test).
# OLMOEV_BATCH: OLMES's --batch-size (the driver sets "auto" for the generation tasks, group B).
set -euo pipefail
ROOT=/fs/ess/PAS2324/zhu.3944/postdyn_svd
export HF_HOME=/fs/scratch/PAS2324/zhu.3944/hf
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export VLLM_CACHE_ROOT=/fs/scratch/PAS2324/zhu.3944/cache/vllm
# a datasets cache of its own: OLMES pins datasets 3, which cannot read what datasets 4 (other venvs) wrote to the
# shared one ("Feature type 'List' not found")
export HF_DATASETS_CACHE=/fs/scratch/PAS2324/zhu.3944/hf/datasets-olmes
# OLMES numbers its result files by the task's place in the expanded suites, and expands some suites from Python
# sets (olmo3:base_easy:qa_rc, qa_bpb): a fixed hash seed keeps that order, so a job that continues finds its files
export PYTHONHASHSEED=0
# torch's compiler builds its kernels' wrappers with $CC, which sbatch brings from the login node: Ascend's Intel
# icc, which Cardinal's nodes do not have
export CC=gcc CXX=g++
if [ "${OLMOEV_ONLINE:-0}" != 1 ]; then export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1; fi
repo=$1 revision=$2 out=$3 max_length=$4
shift 4
cache="$HF_HOME/hub/models--${repo//\//--}"
snapshot="$cache/snapshots/$(cat "$cache/refs/$revision")"
source "$ROOT/venv-olmes/bin/activate"
mkdir -p "$out"
# predictions without metrics were cut off while being written: OLMES would read them and fail
for predictions in "$out"/task-*-predictions.jsonl; do
    [ -e "$predictions" ] && [ ! -e "${predictions%-predictions.jsonl}-metrics.json" ] && rm -f "$predictions"
done
# metrics=N: the tasks done before this job, from which the driver tells a job that made progress
echo "=== $repo@$revision on $(hostname), GPUs ${CUDA_VISIBLE_DEVICES:-none}, metrics=$(ls "$out" | grep -c -- '-metrics.json$') $(date -Is) ==="
# bfloat16 as in training: vLLM's "auto" would run the fp32 OLMo 2 checkpoints in float16. Multiple-choice tasks
# with letter answers are scored from one next token (see olmes_local.py).
python "$ROOT/code/scripts/olmes_local.py" --model "${repo#*/}-$revision" --model-type vllm --gpus "$(nvidia-smi -L | wc -l)" \
    --model-args "{\"model_path\": \"$snapshot\", \"dtype\": \"bfloat16\", \"max_length\": $max_length, \"trust_remote_code\": false}" \
    --task "$@" --output-dir "$out" ${OLMOEV_LIMIT:+--limit "$OLMOEV_LIMIT"} \
    ${OLMOEV_BATCH:+--batch-size "$OLMOEV_BATCH"}
if [ "${OLMOEV_DOWNLOAD_ONLY:-0}" != 1 ]; then touch "$out/DONE"; fi      # a warm-up leaves no results
echo "=== done $(date -Is) ==="
