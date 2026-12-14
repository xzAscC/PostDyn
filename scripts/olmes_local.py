"""Run the olmes command (oe_eval.launch) with the evaluation in this process.

launch.py hands run_eval one shell command that holds the config of every task; for suites as large as the OLMo
papers' (hundreds of tasks) it passes the kernel's 128 KB limit on one argument ("Argument list too long"). Here
launch's subprocess.run parses that command and calls run_eval directly instead. Same arguments as olmes:

  python scripts/olmes_local.py --model ... --task ... --output-dir ...
"""

from __future__ import annotations

import shlex
import types

from oe_eval import launch, run_eval

PREFIX = ["python", "-m", "oe_eval.run_eval"]


def run_here(command: str, shell: bool = True) -> types.SimpleNamespace:
    argv = shlex.split(command)
    assert argv[:3] == PREFIX, argv[:3]
    run_eval.run_eval(vars(run_eval._parser.parse_args(argv[3:])))
    return types.SimpleNamespace(returncode=0)


if __name__ == "__main__":      # vLLM's workers start by spawn and import this file again
    launch.subprocess = types.SimpleNamespace(run=run_here)      # only launch's own reference changes
    launch.main()
