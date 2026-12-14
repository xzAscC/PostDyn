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
# uv's cache may hold a pytrec_eval wheel built with icc: build it again, from source
uv pip install --reinstall-package pytrec_eval --no-binary pytrec_eval --no-cache \
    "pytrec_eval==$(python -c 'from importlib.metadata import version; print(version("pytrec_eval"))')"
# the package leaves out OLMES's data files (AGIEval, the DeepMind Math samples, ...): copy them from the same commit
src=$(mktemp -d)
curl -sL https://github.com/allenai/olmes/archive/5a51f502d463b8cdc4a2dcad7d7096c41ff1197e.tar.gz \
    | tar xz -C "$src" --strip-components=1
site=$(python -c 'import oe_eval, os; print(os.path.dirname(oe_eval.__file__))')
(cd "$src/oe_eval" && find . -type f ! -name '*.py' | rsync -a --ignore-existing --files-from=- ./ "$site/")
rm -r "$src"
python -c "import oe_eval, vllm, transformers, torch, pyarrow; print(vllm.__version__, transformers.__version__, torch.__version__, pyarrow.__version__)"
