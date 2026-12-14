#!/usr/bin/env bash
# The OLMES environment of the OLMo evaluations (run_olmo_evals_osc.sh), on an OSC login node, once:
# OLMES at a fixed commit with its GPU extra (vLLM 0.11.0, which the Olmo 3 paper pins; transformers below 5,
# which runs Olmo 3 without the endless loops of transformers 5), and pyarrow below 20: OLMES pins numpy below 2,
# and the newest pyarrow refuses it. Packages built here (pytrec_eval, which OLMES imports) are built with gcc:
# the login node's default compiler is Ascend's Intel icc, whose runtime libraries Cardinal's nodes do not have.
set -euo pipefail
export UV_CACHE_DIR=/fs/scratch/PAS2324/zhu.3944/uv-cache CC=gcc CXX=g++
cd /fs/ess/PAS2324/zhu.3944/postdyn_svd
uv venv --allow-existing -p 3.12 venv-olmes
source venv-olmes/bin/activate
uv pip install "ai2-olmes[gpu] @ git+https://github.com/allenai/olmes.git@5a51f502d463b8cdc4a2dcad7d7096c41ff1197e" "pyarrow<20"
python -c "import oe_eval, vllm, transformers, torch, pyarrow; print(vllm.__version__, transformers.__version__, torch.__version__, pyarrow.__version__)"
