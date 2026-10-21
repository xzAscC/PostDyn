"""Prepare the SFT problem set: OpenR1-Math word problems with one verified R1 answer each.

Writes eval.jsonl (held-out ID set), train.jsonl (training order) and stats.json
(filter counts and token-length percentiles) into <out-dir>/<run-name>/.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from postdyn.persistence import tee_log
from postdyn.sft_data import (
    DATASET_CONFIG,
    DATASET_ID,
    MATH500_ID,
    TOKENIZER_ID,
    CountTokens,
    normalize_problem,
    prepare,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(ROOT / "logs/sft_data"))
    parser.add_argument("--run-name", default="openr1_default")
    parser.add_argument("--n-eval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--revision", default=None, help="dataset commit (default: the current Hub head)"
    )
    return parser.parse_args(argv)


def _resolve_revision() -> str:
    from huggingface_hub import HfApi

    sha = HfApi().dataset_info(DATASET_ID).sha
    assert sha is not None
    return sha


def _load_rows(revision: str) -> Iterable[Mapping[str, Any]]:
    from datasets import load_dataset

    columns = [
        "uuid", "problem", "answer", "source", "question_type", "generations",
        "correctness_math_verify", "is_reasoning_complete", "finish_reasons",
    ]
    dataset = load_dataset(DATASET_ID, DATASET_CONFIG, split="train", revision=revision)
    return dataset.select_columns(columns)  # pyright: ignore[reportReturnType]


def _load_math500() -> set[str]:
    from datasets import load_dataset

    dataset = load_dataset(MATH500_ID, split="test")
    return {normalize_problem(problem) for problem in dataset["problem"]}  # pyright: ignore[reportIndexIssue]


def _qwen3_token_counter() -> CountTokens:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    return lambda texts: [
        len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]
    ]


def main(
    argv: list[str] | None = None,
    *,
    load_rows: Callable[[str], Iterable[Mapping[str, Any]]] = _load_rows,
    load_math500: Callable[[], set[str]] = _load_math500,
    count_tokens: CountTokens | None = None,
) -> int:
    args = parse_args(argv)
    run_dir = Path(args.out_dir) / args.run_name
    with tee_log(run_dir):
        revision = args.revision or _resolve_revision()
        print(f"dataset {DATASET_ID}/{DATASET_CONFIG} @ {revision}", flush=True)
        meta = {
            "dataset": {"id": DATASET_ID, "config": DATASET_CONFIG, "revision": revision},
            "math500": MATH500_ID,
            "tokenizer": TOKENIZER_ID,
        }
        try:
            prepare(
                load_rows(revision),
                load_math500(),
                count_tokens or _qwen3_token_counter(),
                run_dir,
                n_eval=args.n_eval,
                seed=args.seed,
                meta=meta,
            )
        except FileExistsError as error:
            print(f"error: output exists, choose another --run-name: {error}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
