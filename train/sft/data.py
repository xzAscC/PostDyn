"""Turn the prepared OpenR1-Math JSONL into verl parquet files for the SFT and RL runs.

son.parquet (on-policy SFT, verl RL format) and soff.parquet (off-policy SFT, chat messages)
hold the same problems, in the same order, with the same user prompt. rloff.parquet (off-policy
RL) holds, in the same order, the problems that also have a wrong R1 answer: two rows each, the
soff answer with advantage +1/2 and the wrong answer with advantage -1/2 (r - mean(r) of the pair).

Usage: python -m sft.data --train-jsonl .../train.jsonl --out-dir ... --n 640 [--n-rloff 320]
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


def build_rloff_rows(
    records: Iterable[Mapping[str, Any]], max_prompt_tokens: int, max_total_tokens: int, n: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """First ``n`` records with a wrong R1 answer whose two answers fit, as (rows, counts)."""
    rows: list[dict[str, Any]] = []
    counts = {"kept": 0, "dropped_no_wrong": 0, "dropped_long_prompt": 0, "dropped_long_total": 0}
    for record in records:
        if counts["kept"] == n:
            break
        if not record.get("r1_wrong_answer"):
            counts["dropped_no_wrong"] += 1
            continue
        if record["problem_tokens"] + TEMPLATE_MARGIN > max_prompt_tokens:
            counts["dropped_long_prompt"] += 1
            continue
        longer = max(record["r1_tokens"], record["r1_wrong_tokens"])
        if record["problem_tokens"] + longer + TEMPLATE_MARGIN > max_total_tokens:
            counts["dropped_long_total"] += 1
            continue
        user = {"role": "user", "content": user_prompt(record["problem"])}
        for answer, reward in ((record["r1_answer"], 1.0), (record["r1_wrong_answer"], 0.0)):
            rows.append(
                {
                    "uuid": record["uuid"],
                    "messages": [user, {"role": "assistant", "content": answer}],
                    "reward": reward,
                    "advantage": reward - 0.5,  # r - mean(r) over the pair
                }
            )
        counts["kept"] += 1
    if counts["kept"] < n:
        raise ValueError(
            f"only {counts['kept']} of the requested {n} problems have an r1_wrong_answer and fit the "
            "length limits (records prepared before that field existed have none)"
        )
    return rows, counts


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
    parser.add_argument("--n-rloff", type=int, default=0, help="problems for rloff.parquet (0: none)")
    args = parser.parse_args()

    with open(args.train_jsonl) as f:
        records = (json.loads(line) for line in f)
        rl, sft, counts = build_rows(records, args.max_prompt_tokens, args.max_total_tokens, args.n)
    write_parquets(rl, sft, args.out_dir)
    stats = {**vars(args), "counts": counts}
    if args.n_rloff:
        with open(args.train_jsonl) as f:
            records = (json.loads(line) for line in f)
            rows, stats["counts_rloff"] = build_rloff_rows(
                records, args.max_prompt_tokens, args.max_total_tokens, args.n_rloff
            )
        pd.DataFrame(rows).to_parquet(Path(args.out_dir) / "rloff.parquet")
    (Path(args.out_dir) / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
