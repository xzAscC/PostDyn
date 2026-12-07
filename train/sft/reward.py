"""Reward for on-policy SFT: 1 if math-verify matches the response's final answer to the reference."""

from __future__ import annotations

from typing import Any

from verl.utils.reward_score.math_verify import compute_score as math_verify_score

# The final answer is at the end; parsing only the tail keeps long responses cheap.
TAIL_CHARS = 2000
# sympy can hang on some answers; verl runs math-verify in a subprocess and gives up after this.
TIMEOUT_S = 30.0

# Start verl's subprocess pool now: starting it takes longer than TIMEOUT_S, which scored the
# whole first batch as wrong.
math_verify_score("\\boxed{1}", "1", timeout=600.0)


def compute_score(
    data_source: str, solution_str: str, ground_truth: str, extra_info: Any = None, **kwargs: Any
) -> float:
    return float(math_verify_score(solution_str[-TAIL_CHARS:], ground_truth, timeout=TIMEOUT_S))
