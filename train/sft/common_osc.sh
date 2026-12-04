# Shared settings for son_osc.sh and soff_osc.sh; sourced, not run.
# Defaults are the Qwen3-1.7B-Base functional test; override any of them with env vars.
set -euo pipefail

REPO="$HOME/Documents/PostDyn"
VERL=/fs/ess/PAS2324/zhu.3944/verl
# Project storage, not /fs/scratch: since 2026-10-21 /fs/scratch is degraded at OSC and many
# compute nodes see our scratch dir as a stale file handle. Weight exports of steps before the
# move (1.7B runs) stay in /fs/scratch/PAS2324/zhu.3944/postdyn_sft and on the Hub.
STORE=/fs/ess/PAS2324/zhu.3944
ROOT="$STORE/postdyn_sft"
# A node that cannot read the store: stop at once so the caller can resubmit without it
# (job logs are in $STORE/postdyn_sft_logs for the same reason).
if ! ls "$ROOT" >/dev/null 2>&1; then
    echo "STALE_SCRATCH $(hostname -s)"
    exit 3
fi

MODEL_NAME=${MODEL_NAME:-Qwen3-1.7B-Base}
MODEL="$STORE/models/$MODEL_NAME"     # made by `python -m sft.model`
DATA_TAG=${DATA_TAG:-test}
DATA="$ROOT/data/$DATA_TAG"           # made by `python -m sft.data`
BATCH=${BATCH:-32}                    # problems per optimizer step
STEPS=${STEPS:-8}
SAVE_FREQ=${SAVE_FREQ:-4}             # resume checkpoints (model shards + optimizer)
# fp32 HF weight exports for the analysis: every step up to DENSE_UNTIL, then every EXPORT_EVERY.
export POSTDYN_EXPORT_DENSE_UNTIL=${EXPORT_DENSE_UNTIL:-3}
export POSTDYN_EXPORT_EVERY=${EXPORT_EVERY:-4}
MAX_PROMPT=${MAX_PROMPT:-1024}
MAX_TOTAL=${MAX_TOTAL:-8192}          # prompt + response tokens
LR=${LR:-1e-6}
OFFLOAD=${OFFLOAD:-true}              # FSDP param/optimizer offload, for small GPU counts
TOKENS_PER_GPU=${TOKENS_PER_GPU:-$((2 * MAX_TOTAL))}  # micro-batch token budget per GPU
KEEP_CKPT=${KEEP_CKPT:-2}             # resume checkpoints kept (weight exports are never pruned)
NGPU=${SLURM_GPUS_ON_NODE:-1}
TAG="$(echo "$MODEL_NAME" | tr 'A-Z' 'a-z')-$DATA_TAG${RUN_SUFFIX:-}"

export HF_HOME="$STORE/hf"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export WANDB_DIR="$ROOT/wandb"
export PYTHONPATH="$REPO/train"
export VERL_USE_EXTERNAL_MODULES=sft.plugin
export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID:-local}"
mkdir -p "$WANDB_DIR" "$RAY_TMPDIR"
# Ray keeps worker output (incl. the per-step console metrics) in node-local /tmp; keep a copy.
trap 'cp -r "$RAY_TMPDIR/ray/session_latest/logs" "$ROOT/logs/ray-${SLURM_JOB_ID:-local}" 2>/dev/null || true' EXIT
# SLURM on OSC also sets ROCR_VISIBLE_DEVICES, which verl rejects next to CUDA_VISIBLE_DEVICES.
unset ROCR_VISIBLE_DEVICES
# OSC's default modules point CC/CXX at Intel icc, which nvcc rejects when vLLM/flashinfer
# compile kernels at run time.
export CC=gcc CXX=g++
# GPUs of Ascend's 2-3 GPU nodes sit on different sockets, where direct peer copies have
# corrupted data; NCCL goes through host memory instead.
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
set +u  # the venv activate script reads unset variables
# shellcheck disable=SC1091
source "$VERL/.venv/bin/activate"
set -u

# Both runs use the same optimizer: AdamW, constant LR, no warmup, no weight decay.
OPTIM_COMMON=(lr="$LR" weight_decay=0 lr_scheduler_type=constant lr_warmup_steps_ratio=0 clip_grad=1.0)
# Trainer checkpoints are for resuming only; the analysis uses the exports (see sft/plugin.py).
SAVE_CONTENTS='["model","optimizer","extra"]'

echo "job ${SLURM_JOB_ID:-local} on $(hostname) with $NGPU GPU(s): model=$MODEL data=$DATA batch=$BATCH steps=$STEPS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ "$NGPU" -gt 1 ] && nvidia-smi topo -m

# Per-run directories and W&B identity; call as `setup_run <run name>` before launching.
setup_run() {
    RUN=$1
    CKPT="$ROOT/ckpt/$RUN"
    mkdir -p "$CKPT"
    export POSTDYN_EXPORT_DIR="$CKPT/exports"
    # Steps after the resume checkpoint are redone; drop their old exports, uploads, evals.
    python -m sft.schedule "$CKPT"
    # A resumed job (same $CKPT) continues the same W&B run; metrics reach W&B only once a
    # resume checkpoint covers their step, so steps redone after a preemption are logged once.
    [ -f "$CKPT/wandb_id" ] || echo "$RUN-$(date +%m%d%H%M%S)" | tr '.' '_' > "$CKPT/wandb_id"
    export WANDB_RUN_ID="$(cat "$CKPT/wandb_id")" WANDB_RESUME=allow
    export WANDB_RUN_GROUP="$RUN"  # its eval run (sft.evaluate) joins the same group
    export POSTDYN_LOG_AFTER_CHECKPOINT="$CKPT"
    echo "run $RUN: checkpoints in $CKPT, W&B id $WANDB_RUN_ID"
}
