#!/usr/bin/env bash
#SBATCH --job-name=rloff
#SBATCH --account=PAS2324
#SBATCH --partition=debug-nextgen
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/ess/PAS2324/zhu.3944/postdyn_sft_logs/rloff-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --error=/fs/ess/PAS2324/zhu.3944/postdyn_sft_logs/rloff-%j.err

# Off-policy RL on DeepSeek-R1's answers: per problem the off-policy SFT answer (advantage +1/2)
# and a wrong R1 answer (-1/2), trained with the advantage-weighted token-mean loss of sft/rloff.py;
# no sampling. Everything else as in soff_osc.sh; rlon_osc.sh is the on-policy counterpart.
# Data: rloff.parquet from `python -m sft.data ... --n-rloff <BATCH x STEPS>`.
# Usage: [MODEL_NAME=... BATCH=... STEPS=...] sbatch train/sft/rloff_osc.sh [extra hydra overrides]
source "$HOME/Documents/PostDyn/train/sft/common_osc.sh"
# The SFT trainer's loss becomes the advantage-weighted one (sft/plugin.py).
export POSTDYN_LOSS=advantage
# bf16 weight exports, plus the fp32 master weights at these steps (as in rlon_osc.sh).
export POSTDYN_EXPORT_FP32_STEPS=${EXPORT_FP32_STEPS:-50,100,200,300}
setup_run "rloff-$TAG"

SFT_OPTIM=()
for kv in "${OPTIM_COMMON[@]}"; do SFT_OPTIM+=("optim.$kv"); done

torchrun --standalone --nnodes=1 --nproc_per_node="$NGPU" -m sft.sft_main \
    data.train_files="$DATA/rloff.parquet" \
    data.val_files=null \
    data.messages_key=messages \
    data.custom_cls.path=pkg://sft.plugin \
    data.custom_cls.name=AdvantageSFTDataset \
    data.train_batch_size=$((2 * BATCH)) \
    data.max_length="$MAX_TOTAL" \
    data.truncation=error \
    data.use_dynamic_bsz=True \
    data.max_token_len_per_gpu="$TOKENS_PER_GPU" \
    data.ignore_input_ids_mismatch=False \
    model.path="$MODEL" \
    model.use_remove_padding=True \
    model.enable_gradient_checkpointing=True \
    engine=fsdp \
    engine.param_offload="$OFFLOAD" \
    engine.optimizer_offload="$OFFLOAD" \
    "${SFT_OPTIM[@]}" \
    checkpoint.save_contents="$SAVE_CONTENTS" \
    trainer.logger='["console","wandb"]' \
    trainer.project_name=postdyn-sft \
    trainer.experiment_name="$RUN" \
    trainer.n_gpus_per_node="$NGPU" \
    trainer.default_local_dir="$CKPT" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.max_ckpt_to_keep="$KEEP_CKPT" \
    trainer.test_freq=-1 \
    trainer.total_epochs=1 \
    trainer.total_training_steps="$STEPS" \
    trainer.seed=0 \
    "$@"

echo "=== rloff done $(date -Is) ==="
