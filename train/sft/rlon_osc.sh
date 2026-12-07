#!/usr/bin/env bash
#SBATCH --job-name=rlon
#SBATCH --account=PAS2324
#SBATCH --partition=debug-nextgen
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/ess/PAS2324/zhu.3944/postdyn_sft_logs/rlon-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --error=/fs/ess/PAS2324/zhu.3944/postdyn_sft_logs/rlon-%j.err

# On-policy RL from the base model with the OlmoRL recipe of Olmo 3 RL-Zero (arXiv 2512.13961, Sec. 4.4.1,
# Sec. 6.1, Table 49): GRPO advantages r - mean(r) without std normalization, token-level loss,
# no KL, clip-higher, truncated importance sampling against vLLM's token probabilities, and
# zero-variance groups dropped and replaced by new prompts until the batch is full (verl's sync
# DAPO filtering, standing in for active sampling). One optimizer step per batch, synchronous
# (Olmo 3 allows up to 8 steps of asynchrony). Prompts, reward, lengths and rollout engine are
# those of son_osc.sh; rloff_osc.sh is the off-policy counterpart.
# Usage: [MODEL_NAME=... BATCH=... STEPS=...] sbatch train/sft/rlon_osc.sh [extra hydra overrides]
source "$HOME/Documents/PostDyn/train/sft/common_osc.sh"
N_SAMPLES=${N_SAMPLES:-8}
CLIP_LOW=${CLIP_LOW:-0.2}
CLIP_HIGH=${CLIP_HIGH:-0.272}
TIS_CAP=${TIS_CAP:-2.0}
# bf16 weight exports (the rounded copy the forward pass and vLLM use), plus the fp32 master
# weights at these steps (decided 2026-10-28 for a 300-step run; see sft/schedule.py).
export POSTDYN_EXPORT_FP32_STEPS=${EXPORT_FP32_STEPS:-50,100,200,300}
setup_run "rlon-$TAG"

ACTOR_OPTIM=()
for kv in "${OPTIM_COMMON[@]}"; do ACTOR_OPTIM+=("actor_rollout_ref.actor.optim.$kv"); done

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=False \
    algorithm.use_kl_in_reward=False \
    algorithm.filter_groups.enable=True \
    algorithm.filter_groups.metric=reward \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold="$TIS_CAP" \
    data.train_files="$DATA/son.parquet" \
    data.val_files="$DATA/son.parquet" \
    data.train_batch_size="$BATCH" \
    data.max_prompt_length="$MAX_PROMPT" \
    data.max_response_length=$((MAX_TOTAL - MAX_PROMPT)) \
    data.truncation=error \
    data.shuffle=False \
    reward.custom_reward_function.path="$REPO/train/sft/reward.py" \
    reward.custom_reward_function.name=compute_score \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    "${ACTOR_OPTIM[@]}" \
    actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH" \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$TOKENS_PER_GPU" \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.clip_ratio_low="$CLIP_LOW" \
    actor_rollout_ref.actor.clip_ratio_high="$CLIP_HIGH" \
    actor_rollout_ref.actor.fsdp_config.param_offload="$OFFLOAD" \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="$OFFLOAD" \
    actor_rollout_ref.actor.checkpoint.save_contents="$SAVE_CONTENTS" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n="$N_SAMPLES" \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$TOKENS_PER_GPU" \
    trainer.v1.trainer_mode=sync \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name=postdyn-sft \
    trainer.experiment_name="$RUN" \
    trainer.n_gpus_per_node="$NGPU" \
    trainer.nnodes=1 \
    trainer.default_local_dir="$CKPT" \
    trainer.rollout_data_dir="$CKPT/rollouts" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.max_actor_ckpt_to_keep="$KEEP_CKPT" \
    trainer.test_freq=-1 \
    trainer.val_before_train=False \
    trainer.total_epochs=1 \
    trainer.total_training_steps="$STEPS" \
    ray_kwargs.ray_init.runtime_env.py_executable=null \
    "$@"

echo "=== rlon done $(date -Is) ==="
