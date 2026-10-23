"""Accuracy of a checkpoint on the ID set (held-out OpenR1-Math), MATH-500 and MMLU-Pro.

Same chat template and math instruction as training; one sample per problem at temperature
0.6, top-p 0.95 (the setting DeepSeek-R1 and Qwen3 recommend; --temperature 0 is greedy, which
loops until the length cap after long-CoT SFT); math answers are checked with math-verify (as
the training reward), MMLU-Pro by the boxed option letter.

Usage: python -m sft.evaluate --run-dir <ckpt dir> --base-model <dir> --id-jsonl .../eval.jsonl
           [--max-tokens 7168] [--n-mmlu 1000] [--limit N] [--temperature T] [--top-p P]
Results: <ckpt dir>/<eval dir>/step_<n>.json, and the W&B run <run>-<eval dir> (x axis: training
step); the eval dir is named after the decoding (see eval_dir_name).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

from sft.data import user_prompt

CHOICE_INSTRUCTION = "Please reason step by step, and put the letter of your final answer within \\boxed{}."
LETTERS = "ABCDEFGHIJKLMNOP"
EVAL_CHUNK = 128  # rows generated and saved together
# Content of \boxed{...}, allowing one level of nested braces (e.g. \text{B}).
BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
TEXT_CMD = re.compile(r"\\text(?:bf)?\{([^{}]*)\}")
# An option letter at the start, not part of a word: "E", "(B)", "E. 6,225 years old".
LEADING_LETTER = re.compile(r"^\W*([A-P])(?![A-Za-z])")
T = TypeVar("T")


def mmlu_pro_prompt(question: str, options: Sequence[str]) -> str:
    lines = "\n".join(f"{LETTERS[i]}. {option}" for i, option in enumerate(options))
    return f"{question}\n\nOptions:\n{lines}\n\n{CHOICE_INSTRUCTION}"


def boxed_letter(text: str) -> str | None:
    """Option letter of the last \\boxed{...} in ``text``, or None."""
    found = BOXED.findall(text)
    if not found:
        return None
    match = LEADING_LETTER.match(TEXT_CMD.sub(r"\1", found[-1]).strip())
    return match.group(1) if match else None


def sample_rows(rows: Sequence[T], n: int, seed: int) -> list[T]:
    """A fixed random subset of ``n`` rows, in their original order (all rows if fewer)."""
    if n >= len(rows):
        return list(rows)
    keep = sorted(random.Random(seed).sample(range(len(rows)), n))
    return [rows[i] for i in keep]


def load_tasks(id_jsonl: str, n_mmlu: int, seed: int) -> dict[str, list[dict[str, Any]]]:
    """Per task: rows with ``prompt`` (user message), ``answer`` and ``kind`` (math or choice)."""
    from datasets import load_dataset

    with open(id_jsonl) as f:
        id_rows = [json.loads(line) for line in f]
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    mmlu = sample_rows(list(load_dataset("TIGER-Lab/MMLU-Pro", split="test")), n_mmlu, seed)
    return {
        "id": [{"prompt": user_prompt(r["problem"]), "answer": r["answer"], "kind": "math"} for r in id_rows],
        "math500": [{"prompt": user_prompt(r["problem"]), "answer": r["answer"], "kind": "math"} for r in math500],
        "mmlu_pro": [
            {"prompt": mmlu_pro_prompt(r["question"], r["options"]), "answer": r["answer"], "kind": "choice"}
            for r in mmlu
        ],
    }


def select_models(models: list[tuple[int, Any]], steps: Sequence[int] | None) -> list[tuple[int, Any]]:
    """The (step, model) pairs to evaluate: all, or only ``steps``."""
    return [m for m in models if steps is None or m[0] in steps]


def score(row: dict[str, Any], output: str) -> float:
    if row["kind"] == "choice":
        return float(boxed_letter(output) == row["answer"])
    from sft.reward import compute_score

    return compute_score("eval", output, row["answer"])


def load_done_rows(path: Path) -> list[dict[str, Any]]:
    """Rows already scored in ``path``; a last line cut off by a killed job is dropped."""
    if not path.exists():
        return []
    rows, lines = [], path.read_text().splitlines(keepends=True)
    for line in lines:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    if len(rows) < len(lines) or (lines and not lines[-1].endswith("\n")):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def eval_dir_name(temperature: float, top_p: float) -> str:
    """Results folder in a run: ``eval`` for greedy decoding, else named after the sampling settings."""
    return "eval" if temperature == 0 else f"eval-t{temperature:g}-p{top_p:g}"


def evaluate_model(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate one model; write per-task outputs and a results JSON under ``args.out_dir``."""
    from vllm import LLM, SamplingParams

    tasks = load_tasks(args.id_jsonl, args.n_mmlu, args.seed)
    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed)
    tokenizer = llm.get_tokenizer()
    stop = [tokenizer.convert_tokens_to_ids(t) for t in ("<|endoftext|>", "<|im_end|>")]
    params = SamplingParams(
        temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, stop_token_ids=stop
    )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"model": args.model, "step": args.step, "max_tokens": args.max_tokens}
    results |= {"temperature": args.temperature, "top_p": args.top_p, "seed": args.seed}
    for name in args.tasks:
        rows = tasks[name][: args.limit] if args.limit else tasks[name]
        path = out / f"step_{args.step}.{name}.jsonl"
        # Rows are scored in a fixed order and appended chunk by chunk, so a job that hits its
        # time limit leaves finished rows behind and the next job continues after them.
        for begin in range(len(load_done_rows(path)), len(rows), EVAL_CHUNK):
            chunk = rows[begin : begin + EVAL_CHUNK]
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True
                )
                for r in chunk
            ]
            outputs = [o.outputs[0].text for o in llm.generate(prompts, params)]
            text = "".join(json.dumps({**r, "output": o, "score": score(r, o)}) + "\n" for r, o in zip(chunk, outputs))
            with open(path, "a") as f:
                f.write(text)
            print(f"step {args.step} {name}: {begin + len(chunk)}/{len(rows)} rows", flush=True)
        scores = [r["score"] for r in load_done_rows(path)]
        results[name] = {"n": len(scores), "accuracy": sum(scores) / len(scores)}
        print(f"step {args.step} {name}: {results[name]}", flush=True)
    return results


def log_to_wandb(results: dict[str, Any], run_id: str, name: str, group: str | None, step: int) -> None:
    """Accuracy at this training step, in the run's W&B eval run (x axis: training step)."""
    import wandb

    run = wandb.init(project="postdyn-sft", id=run_id, name=name, group=group, resume="allow")
    tasks = [k for k, v in results.items() if isinstance(v, dict)]
    run.log({f"eval/{task}_accuracy": results[task]["accuracy"] for task in tasks}, step=step)
    run.finish()


def main() -> None:
    from sft.schedule import finished_exports

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", help="evaluate the base model (step 0) and every new export of a run")
    parser.add_argument("--base-model", help="with --run-dir: the model the run started from")
    parser.add_argument("--model", help="evaluate this one model (used per step by --run-dir)")
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--out-dir", help="with --model: where to write results")
    parser.add_argument("--wandb-id", help="with --model: W&B run to log to")
    parser.add_argument("--wandb-name")
    parser.add_argument("--wandb-group", help="the training run's name, to show both together")
    parser.add_argument("--id-jsonl", required=True)
    parser.add_argument("--max-tokens", type=int, default=7168)
    parser.add_argument("--n-mmlu", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=0, help="first N rows per task (0: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.6, help="0: greedy")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--tasks", nargs="*", default=["id", "math500", "mmlu_pro"])
    parser.add_argument("--eval-steps", type=int, nargs="*", help="with --run-dir: only these steps")
    args, _ = parser.parse_known_args()

    if args.model:
        results = evaluate_model(args)
        if args.wandb_id:
            log_to_wandb(results, args.wandb_id, args.wandb_name or args.wandb_id, args.wandb_group, args.step)
        # Written last: its presence marks the step as evaluated (and logged).
        (Path(args.out_dir) / f"step_{args.step}.json").write_text(json.dumps(results, indent=2))
        return

    # One process per model, so vLLM frees the GPU between checkpoints.
    run = Path(args.run_dir)
    out_dir = run / eval_dir_name(args.temperature, args.top_p)
    out_dir.mkdir(parents=True, exist_ok=True)
    # W&B never reuses the id of a deleted run, so the eval run's id is made once and stored.
    id_file = out_dir / "wandb_id"
    if not id_file.exists():
        train_id = (run / "wandb_id").read_text().strip()
        id_file.write_text(f"{train_id}-{out_dir.name.replace('.', '_')}-{time.strftime('%m%d%H%M%S')}\n")
    eval_id = id_file.read_text().strip()
    models = select_models([(0, Path(args.base_model))] + finished_exports(run / "exports"), args.eval_steps)
    shared = sys.argv[1:]
    for step, model in models:
        if (out_dir / f"step_{step}.json").exists():
            continue
        cmd = [sys.executable, "-m", "sft.evaluate", *shared, "--model", str(model), "--step", str(step)]
        cmd += ["--out-dir", str(out_dir), "--wandb-id", eval_id, "--wandb-name", f"{run.name}-{out_dir.name}"]
        cmd += ["--wandb-group", run.name]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
