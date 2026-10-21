#!/usr/bin/env bash
#SBATCH --job-name=eval
#SBATCH --account=PAS2324
#SBATCH --partition=debug-nextgen
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/scratch/PAS2324/zhu.3944/postdyn_sft/logs/eval-%j.out
#SBATCH --error=/fs/scratch/PAS2324/zhu.3944/postdyn_sft/logs/eval-%j.err

# Evaluate the base model (step 0) and every new weight export of one run; results go to
# <ckpt dir>/eval/ and to the W&B run <run>-eval. Already evaluated steps are skipped.
# Usage: RUN=soff-qwen3-1.7b-base-test MODEL_NAME=... sbatch train/sft/eval_osc.sh [--limit N] [--n-mmlu N]
source "$HOME/Documents/PostDyn/train/sft/common_osc.sh"
# flashinfer's sampler is compiled at run time and needs cuRAND headers that OSC's CUDA lacks.
export VLLM_USE_FLASHINFER_SAMPLER=0

python -m sft.evaluate \
    --run-dir "$ROOT/ckpt/$RUN" \
    --base-model "$MODEL" \
    --id-jsonl "$REPO/logs/sft_data/openr1_default/eval.jsonl" \
    --max-tokens $((MAX_TOTAL - MAX_PROMPT)) \
    "$@"

echo "=== eval done $(date -Is) ==="
