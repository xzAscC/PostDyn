"""Run the olmes command (oe_eval.launch) with the evaluation in this process.

launch.py hands run_eval one shell command that holds the config of every task; for suites as large as the OLMo
papers' (hundreds of tasks) it passes the kernel's 128 KB limit on one argument ("Argument list too long"). Here
launch's subprocess.run parses that command and calls run_eval directly instead.

OLMES pins lm_eval 0.4.3, whose vLLM model calls LLM.generate(prompt_token_ids=...), an argument vLLM 0.11 (which
OLMES also pins) no longer takes: every log-likelihood and generation request fails. LLM.generate is wrapped to
turn that argument into TokensPrompt inputs, the form vLLM 0.11 takes, and nothing else changes.

Multiple-choice tasks whose answers are letters (" A", " B", ...) use OLMES's single-token scoring (what
--vllm-for-mc turns on for every task): one request per question, scored from the top-20 log-probabilities of the
next token, instead of the full prompt per option (vLLM computes prompt log-probabilities without its prefix
cache; MMLU-Pro has ten options with 5-shot prompts). Accuracy stays exact unless no option is in the top 20
("no_answer" in the metrics; then OLMES picks the first option). The log-likelihood columns of such a task
(sum_logits_corr, bits_per_byte_corr, ...) are not, since an option outside the top 20 gets -999; collect_olmo_evals.py
leaves them out. Every other task, the cloze (RC) and BPB tasks among them, is scored exactly, even when its
answers are single tokens (" yes", " no").

vLLM takes 90% of the GPU by default and fills what it does not need for the weights with its KV cache; the
log-likelihood tasks then run out of memory on a 40 GB A100 (prompt log-probabilities of a request: tokens x
vocabulary, 10 bytes each, several GB). HEADROOM stays outside vLLM's share on every GPU. A model whose weights
leave less than that for the KV cache (OLMo 2 13B, 25.6 GiB, on one A100 40GB) gets OLMOEV_MEMORY=<share>:<tokens>
from the driver instead (a colon: sbatch --export splits on commas): that share, and steps of at most <tokens>
tokens, which bound the prompt log-probabilities of a step (3.8 GiB for 4096 tokens) to what stays outside it.

With OLMOEV_DOWNLOAD_ONLY=1 it only fetches each task's data into the datasets cache (no model, no GPU), so that
the jobs, which run offline, find it; on a login node, online. The process ends with os._exit: an exception in the
main thread otherwise leaves vLLM's engine process holding the job until its time limit. Same arguments as olmes:

  python scripts/olmes_local.py --model ... --task ... --output-dir ...
"""

from __future__ import annotations

import os
import re
import shlex
import sys
import traceback
import types

from oe_eval import launch, run_eval
from oe_eval.models.eleuther_vllm_causallms import VLLM_Verbose
from vllm import LLM, TokensPrompt

LETTER = re.compile(r"\s?[A-Z]")
HEADROOM = 12 * 2**30      # bytes

PREFIX = ["python", "-m", "oe_eval.run_eval"]


def run_here(command: str, shell: bool = True) -> types.SimpleNamespace:
    argv = shlex.split(command)
    assert argv[:3] == PREFIX, argv[:3]
    args = vars(run_eval._parser.parse_args(argv[3:]))
    if os.environ.get("OLMOEV_DOWNLOAD_ONLY") == "1":
        for config in run_eval.process_eval_args(args)["tasks_config"]:
            run_eval.load_task(config).download()
            print("downloaded", config["task_name"], flush=True)
    else:
        run_eval.run_eval(args)
    return types.SimpleNamespace(returncode=0)


def generate_from_ids(generate):
    def wrapped(self, *args, prompt_token_ids=None, **kwargs):
        if prompt_token_ids is not None:
            args = ([TokensPrompt(prompt_token_ids=list(ids)) for ids in prompt_token_ids], *args)
        return generate(self, *args, **kwargs)
    return wrapped


def single_token_for_letters(loglikelihood):
    def wrapped(self, requests, *args, **kwargs):
        self.vllm_for_mc = bool(requests) and all(LETTER.fullmatch(r.continuation) for r in requests)
        return loglikelihood(self, requests, *args, **kwargs)
    return wrapped


def with_headroom(init):
    def wrapped(self, *args, **kwargs):
        from vllm.platforms import current_platform
        if os.environ.get("OLMOEV_MEMORY"):
            share, tokens = os.environ["OLMOEV_MEMORY"].split(":")
            kwargs.update(gpu_memory_utilization=float(share), max_num_batched_tokens=int(tokens))
            return init(self, *args, **kwargs)
        total = current_platform.get_device_total_memory()      # NVML: no CUDA here, so vLLM may still fork
        kwargs.setdefault("gpu_memory_utilization", round(1 - HEADROOM / total, 2))
        return init(self, *args, **kwargs)
    return wrapped


if __name__ == "__main__":      # vLLM's workers start by spawn and import this file again
    launch.subprocess = types.SimpleNamespace(run=run_here)      # only launch's own reference changes
    LLM.generate = generate_from_ids(LLM.generate)      # requests are made in this process, not in vLLM's workers
    VLLM_Verbose.loglikelihood_verbose = single_token_for_letters(VLLM_Verbose.loglikelihood_verbose)
    VLLM_Verbose.__init__ = with_headroom(VLLM_Verbose.__init__)
    try:
        launch.main()      # ends with sys.exit(0) when every task ran
        code = 0
    except SystemExit as stop:
        code = stop.code if isinstance(stop.code, int) else int(stop.code is not None)
    except BaseException:      # KeyboardInterrupt too
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
