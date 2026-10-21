#!/usr/bin/env bash
#SBATCH --job-name=soff
#SBATCH --account=PAS2324
#SBATCH --partition=debug-nextgen
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/scratch/PAS2324/zhu.3944/postdyn_sft/logs/soff-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --error=/fs/scratch/PAS2324/zhu.3944/postdyn_sft/logs/soff-%j.err

# Off-policy SFT on the DeepSeek-R1 answers, same problems and order as son_osc.sh.
# Usage: [MODEL_NAME=... BATCH=... STEPS=...] sbatch train/sft/soff_osc.sh [extra hydra overrides]
source "$HOME/Documents/PostDyn/train/sft/common_osc.sh"
setup_run "soff-$TAG"

SFT_OPTIM=()
for kv in "${OPTIM_COMMON[@]}"; do SFT_OPTIM+=("optim.$kv"); done

torchrun --standalone --nnodes=1 --nproc_per_node="$NGPU" -m sft.sft_main \
    data.train_files="$DATA/soff.parquet" \
    data.val_files=null \
    data.messages_key=messages \
    data.train_batch_size="$BATCH" \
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

echo "=== soff done $(date -Is) ==="
