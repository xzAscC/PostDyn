#!/usr/bin/env bash
#SBATCH --job-name=son
#SBATCH --account=PAS2324
#SBATCH --partition=debug-nextgen
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/scratch/PAS2324/zhu.3944/postdyn_sft/logs/son-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --error=/fs/scratch/PAS2324/zhu.3944/postdyn_sft/logs/son-%j.err

# On-policy SFT (RAFT) with verl's PPO loop: per problem sample N responses from the current
# model, keep one correct response, train it with the SFT loss; one optimizer step per batch.
# Usage: [MODEL_NAME=... BATCH=... STEPS=...] sbatch train/sft/son_osc.sh [extra hydra overrides]
source "$HOME/Documents/PostDyn/train/sft/common_osc.sh"
N_SAMPLES=${N_SAMPLES:-8}
setup_run "son-$TAG"
export POSTDYN_RAFT_SEED=${POSTDYN_RAFT_SEED:-0}

ACTOR_OPTIM=()
for kv in "${OPTIM_COMMON[@]}"; do ACTOR_OPTIM+=("actor_rollout_ref.actor.optim.$kv"); done

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=raft \
    algorithm.use_kl_in_reward=False \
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
    actor_rollout_ref.actor.policy_loss.loss_mode=sft \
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

echo "=== son done $(date -Is) ==="
