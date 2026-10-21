"""Turn the prepared OpenR1-Math JSONL into verl parquet files for the two SFT runs.

son.parquet (on-policy SFT, verl RL format) and soff.parquet (off-policy SFT, chat messages)
hold the same problems, in the same order, with the same user prompt.

Usage: python -m sft.data --train-jsonl .../train.jsonl --out-dir ... --n 640
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
DATA_SOURCE = "openr1_math"
# Chat template and instruction tokens on top of the raw problem/answer counts.
TEMPLATE_MARGIN = 128


def user_prompt(problem: str) -> str:
    return f"{problem}\n\n{INSTRUCTION}"


def build_rows(
    records: Iterable[Mapping[str, Any]], max_prompt_tokens: int, max_total_tokens: int, n: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """First ``n`` records that fit both length limits, as (RL rows, SFT rows, counts)."""
    rl: list[dict[str, Any]] = []
    sft: list[dict[str, Any]] = []
    counts = {"kept": 0, "dropped_long_prompt": 0, "dropped_long_total": 0}
    for record in records:
        if len(rl) == n:
            break
        if record["problem_tokens"] + TEMPLATE_MARGIN > max_prompt_tokens:
            counts["dropped_long_prompt"] += 1
            continue
        if record["problem_tokens"] + record["r1_tokens"] + TEMPLATE_MARGIN > max_total_tokens:
            counts["dropped_long_total"] += 1
            continue
        user = {"role": "user", "content": user_prompt(record["problem"])}
        rl.append(
            {
                "data_source": DATA_SOURCE,
                "prompt": [user],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": record["answer"]},
                "extra_info": {"uuid": record["uuid"], "index": len(rl)},
            }
        )
        sft.append(
            {
                "uuid": record["uuid"],
                "messages": [user, {"role": "assistant", "content": record["r1_answer"]}],
            }
        )
        counts["kept"] += 1
    if len(rl) < n:
        raise ValueError(f"only {len(rl)} of the requested {n} problems fit the length limits")
    return rl, sft, counts


def write_parquets(rl: list[dict[str, Any]], sft: list[dict[str, Any]], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rl).to_parquet(out / "son.parquet")
    pd.DataFrame(sft).to_parquet(out / "soff.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n", type=int, required=True, help="problems = steps x problems per step")
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-total-tokens", type=int, default=8192)
    args = parser.parse_args()

    with open(args.train_jsonl) as f:
        records = (json.loads(line) for line in f)
        rl, sft, counts = build_rows(records, args.max_prompt_tokens, args.max_total_tokens, args.n)
    write_parquets(rl, sft, args.out_dir)
    stats = {**vars(args), "counts": counts}
    (Path(args.out_dir) / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
