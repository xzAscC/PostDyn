"""SFT data preparation: OpenR1-Math problems with one verified DeepSeek-R1 answer each.

The off-policy SFT run trains on the chosen R1 answer; the on-policy run uses the
same problems and answers but generates its own responses. Lengths are only
measured here; the length cut is chosen later from ``stats.json``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
import hashlib
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

from postdyn.persistence import append_jsonl, atomic_write_json, close_all_jsonl_handles

DATASET_ID = "open-r1/OpenR1-Math-220k"
DATASET_CONFIG = "default"
MATH500_ID = "HuggingFaceH4/MATH-500"
TOKENIZER_ID = "Qwen/Qwen3-8B-Base"
QUESTION_TYPE = "math-word-problem"
PERCENTILES = (50, 75, 90, 95, 99)
LENGTH_THRESHOLDS = (4096, 8192, 16384, 32768)

CountTokens = Callable[[list[str]], list[int]]


def normalize_problem(text: str) -> str:
    """Lowercase and collapse whitespace, for exact-match overlap checks."""
    return " ".join(text.lower().split())


def _flag(values: Sequence[Any] | None, index: int) -> Any:
    return values[index] if values is not None and index < len(values) else None


def r1_candidates(row: Mapping[str, Any]) -> list[str]:
    """R1 generations verified correct by math-verify, complete, and not cut off."""
    correct = row.get("correctness_math_verify")
    complete = row.get("is_reasoning_complete")
    finish = row.get("finish_reasons")
    candidates: list[str] = []
    for index, text in enumerate(row.get("generations") or []):
        if _flag(correct, index) is not True or _flag(complete, index) is not True:
            continue
        # finish_reasons is often null; only a recorded reason other than "stop" rejects.
        if _flag(finish, index) not in (None, "stop"):
            continue
        candidates.append(text)
    return candidates


def r1_wrong(row: Mapping[str, Any]) -> list[str]:
    """R1 generations that math-verify marks wrong (the negatives of off-policy RL)."""
    correct = row.get("correctness_math_verify")
    return [text for index, text in enumerate(row.get("generations") or []) if _flag(correct, index) is False]


def select_problems(
    rows: Iterable[Mapping[str, Any]], excluded: set[str], seed: int
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Keep math word problems with an answer and an R1 candidate, outside ``excluded``."""
    counts: Counter[str] = Counter()
    kept: list[dict[str, str]] = []
    for row in rows:
        counts["rows"] += 1
        answer = (row.get("answer") or "").strip()
        if row.get("question_type") != QUESTION_TYPE:
            counts["dropped_question_type"] += 1
        elif not answer:
            counts["dropped_empty_answer"] += 1
        elif normalize_problem(row["problem"]) in excluded:
            counts["dropped_math500_overlap"] += 1
        elif not (candidates := r1_candidates(row)):
            counts["dropped_no_r1_candidate"] += 1
        else:
            # Some rows have no uuid; derive a stable one from the problem text.
            uid = row.get("uuid") or "sha1-" + hashlib.sha1(row["problem"].encode()).hexdigest()[:16]
            # Seeded per problem, so the choice does not depend on the other rows.
            choice = random.Random(f"{seed}:{uid}").choice(candidates)
            wrong = r1_wrong(row)
            kept.append(
                {
                    "uuid": uid,
                    "problem": row["problem"],
                    "answer": answer,
                    "source": row.get("source") or "",
                    "r1_answer": choice,
                    # A separate seed keeps r1_answer as it was before this field existed.
                    "r1_wrong_answer": random.Random(f"{seed}:{uid}:wrong").choice(wrong) if wrong else "",
                }
            )
    counts["with_r1_wrong"] = sum(1 for record in kept if record["r1_wrong_answer"])
    counts["kept"] = len(kept)
    return kept, dict(counts)


def length_stats(values: Sequence[int]) -> dict[str, Any]:
    """Percentiles, mean, max and counts above the candidate length cuts."""
    array = np.asarray(values)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        **{f"p{p}": float(np.percentile(array, p)) for p in PERCENTILES},
        "max": int(array.max()),
        "above": {str(t): int((array > t).sum()) for t in LENGTH_THRESHOLDS},
    }


def split_records(
    records: Sequence[Mapping[str, Any]], n_eval: int, seed: int
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Sort by uuid, shuffle with ``seed``, and hold out the first ``n_eval``."""
    ordered = sorted(records, key=lambda record: record["uuid"])
    random.Random(seed).shuffle(ordered)
    return ordered[:n_eval], ordered[n_eval:]


def _count_in_batches(texts: list[str], count_tokens: CountTokens, label: str) -> list[int]:
    batch = 2048
    counts: list[int] = []
    for start in range(0, len(texts), batch):
        counts.extend(count_tokens(texts[start : start + batch]))
        print(f"tokenized {label}: {len(counts)}/{len(texts)}", flush=True)
    return counts


def prepare(
    rows: Iterable[Mapping[str, Any]],
    math500_problems: set[str],
    count_tokens: CountTokens,
    out_dir: str | os.PathLike[str],
    n_eval: int,
    seed: int,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Filter, measure and split; write eval.jsonl, train.jsonl and stats.json."""
    out = Path(out_dir)
    for name in ("eval.jsonl", "train.jsonl", "stats.json"):
        if (out / name).exists():
            raise FileExistsError(out / name)
    stats: dict[str, Any] = {**(meta or {}), "seed": seed, "n_eval": n_eval}

    kept, counts = select_problems(rows, math500_problems, seed)
    stats["counts"] = counts
    print(f"filter counts: {counts}", flush=True)
    atomic_write_json(out / "stats.json", stats)

    problem_tokens = _count_in_batches([r["problem"] for r in kept], count_tokens, "problems")
    r1_tokens = _count_in_batches([r["r1_answer"] for r in kept], count_tokens, "R1 answers")
    with_wrong = [i for i, r in enumerate(kept) if r["r1_wrong_answer"]]
    wrong_counts = _count_in_batches([kept[i]["r1_wrong_answer"] for i in with_wrong], count_tokens, "wrong R1 answers")
    wrong_tokens = [0] * len(kept)
    for i, n in zip(with_wrong, wrong_counts, strict=True):
        wrong_tokens[i] = n
    measured = [
        {**record, "problem_tokens": p, "r1_tokens": a, "r1_wrong_tokens": w}
        for record, p, a, w in zip(kept, problem_tokens, r1_tokens, wrong_tokens, strict=True)
    ]
    stats["tokens"] = {
        "problem": length_stats(problem_tokens),
        "r1_answer": length_stats(r1_tokens),
        "total": length_stats([p + a for p, a in zip(problem_tokens, r1_tokens)]),
    }
    atomic_write_json(out / "stats.json", stats)

    eval_set, train = split_records(measured, n_eval, seed)
    for name, records in (("eval.jsonl", eval_set), ("train.jsonl", train)):
        for record in records:
            append_jsonl(out / name, record)
    close_all_jsonl_handles()
    stats["split"] = {"eval": len(eval_set), "train": len(train)}
    atomic_write_json(out / "stats.json", stats)
    print(f"split: {stats['split']}", flush=True)
    return stats
