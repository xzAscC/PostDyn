"""Downstream tasks of the Pythia paper at many checkpoints of one model, with lm-eval (zero-shot).

Tasks: the eight of the Pythia paper (LAMBADA, PIQA, WinoGrande, WSC, ARC-Easy, ARC-Challenge, SciQ, LogiQA),
BLiMP (67 sets of minimal pairs) and WikiText-2 (rolling log-likelihood of whole articles). The tasks are built
once per job and reused for every checkpoint; the model is read from the Hugging Face cache, revision
"step<N>", in --dtype, and the tokenizer from --tokenizer-revision (Pythia uses one tokenizer at every step).

For each step it writes:
  items/step<N>.json.gz   per task and example: the log-likelihood of every choice (or of the continuation, or of
                          the whole article), the index of the correct choice, and lm-eval's per-example metrics;
                          the examples are in the same order at every step, so steps can be compared pairwise
  records-p<i>.jsonl      one line per step: lm-eval's metrics per task and group, the number of examples, and
                          logp_correct, the mean log-likelihood of the correct choice (or continuation)
The record is written after its items, so a step with a record is complete. --part i/n takes every n-th step
of an order in which every prefix is spread evenly over the steps, so that a run cut short still covers the
whole range; a job evaluates only steps without a record in any records-*.jsonl of the folder, and stops before
a step that would not end within --stop-after seconds. A folder holds one configuration (CONFIG): a record
made with another one stops the run.

Environment: a separate venv from configs/lmeval_requirements.txt (lm-eval needs transformers 4.x; datasets 3.x
runs the loading scripts of LogiQA and WikiText).

  python scripts/run_downstream_evals.py --model EleutherAI/pythia-160m --steps 1000:143000:1000 --part 0/2 \
      --output results/downstream/pythia-160m --stop-after 10000
"""

from __future__ import annotations

import argparse
import functools
import gzip
import json
import math
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from postdyn.persistence import append_jsonl, read_jsonl, tee_log  # noqa: E402

TASKS = ["lambada_openai", "piqa", "winogrande", "wsc", "arc_easy", "arc_challenge", "sciq", "logiqa", "blimp"]
ROLLING = ["wikitext"]      # 2048-token windows: a smaller batch


def parse_steps(text: str) -> list[int]:
    """"a:b:c" is range(a, b + 1, c); parts are joined by commas."""
    steps: list[int] = []
    for piece in text.split(","):
        if ":" in piece:
            start, stop, stride = (int(x) for x in piece.split(":"))
            steps.extend(range(start, stop + 1, stride))
        else:
            steps.append(int(piece))
    return steps


def spread_order(steps: list[int]) -> list[int]:
    """The steps ordered by the bit-reversed index: the first 2^k of them are evenly spaced."""
    bits = max(1, (len(steps) - 1).bit_length())
    return [steps[i] for i in sorted(range(len(steps)), key=lambda i: int(f"{i:0{bits}b}"[::-1], 2))]


def part_of(steps: list[int], part: str) -> list[int]:
    """Part "i/n": every n-th step of the spread order, starting at the i-th."""
    index, count = (int(x) for x in part.split("/"))
    return spread_order(steps)[index::count]


def sample_numbers(sample: dict[str, Any]) -> tuple[str, list[float], int | None]:
    """(kind, log-likelihoods, index of the correct choice) of one logged lm-eval sample.

    A choice task holds one (log-likelihood, is-greedy) pair per choice and the index of the correct one in
    "gold" (added by make_evaluate; WinoGrande's target is the shared continuation) or else in "target", a
    continuation task (LAMBADA) one pair, a rolling task (WikiText) one log-likelihood of the whole document."""
    resps = sample["filtered_resps"]
    if not isinstance(resps[0], (list, tuple)):
        return "rolling", [float(r) for r in resps], None
    ll = [float(r[0]) for r in resps]
    if len(ll) == 1:
        return "continuation", ll, None
    target = sample.get("gold", sample["target"])
    if not isinstance(target, int) or isinstance(target, bool):
        raise ValueError(f"choice sample {sample.get('doc_id')} has target {target!r}, not a choice index")
    return "choice", ll, target


def correct_logp(kind: str, ll: list[float], gold: int | None) -> float | None:
    """Log-likelihood of the correct choice or continuation; none for a rolling document."""
    if kind == "choice":
        return ll[gold]  # type: ignore[index]
    return ll[0] if kind == "continuation" else None


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, (list, tuple)):
        return [_rounded(v) for v in value]
    return value


def _finite(name: str, values: Any) -> None:
    flat = values if isinstance(values, list) else [values]
    for value in flat:
        if isinstance(value, list):
            _finite(name, value)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{name}: a value is not finite ({value})")


def summarize(results: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the record of one step without its identity, the items) from lm-eval's evaluate() output."""
    tasks: dict[str, dict[str, Any]] = {}
    for name, values in {**results["results"], **results.get("groups", {})}.items():
        metrics = {key.split(",")[0]: value for key, value in values.items()
                   if key != "alias" and isinstance(value, (int, float)) and not isinstance(value, bool)}
        _finite(name, list(metrics.values()))
        tasks[name] = metrics
    items: dict[str, Any] = {}
    for name, samples in results.get("samples", {}).items():
        rows = [sample_numbers(sample) for sample in samples]
        kinds = {kind for kind, _, _ in rows}
        if len(kinds) != 1:
            raise ValueError(f"{name}: samples of several kinds {kinds}")
        kind = kinds.pop()
        for _, ll, _ in rows:
            _finite(name, ll)
        tasks.setdefault(name, {})["n"] = len(samples)
        if kind != "rolling":
            logps = [correct_logp(kind, ll, gold) for kind, ll, gold in rows]
            tasks[name]["logp_correct"] = sum(logps) / len(logps)  # type: ignore[arg-type]
        names = samples[0].get("metrics", [])
        items[name] = {"kind": kind, "doc_id": [s["doc_id"] for s in samples], "gold": [g for _, _, g in rows],
                       "ll": _rounded([ll for _, ll, _ in rows]),
                       "metrics": {m: _rounded([s[m] for s in samples]) for m in names}}
    return {"n_shot": dict(results.get("n-shot", {})), "tasks": tasks}, items


CONFIG = ("model", "dtype", "limit", "batch_size", "rolling_batch_size", "tokenizer_revision", "lm_eval",
          "transformers")      # what a record's numbers depend on; one folder holds one configuration


def done_steps(folder: Path, meta: dict[str, Any] | None = None) -> set[int]:
    """Steps with a record in any part's records file. With meta, a record made with another configuration (a
    smoke test with --limit, another batch size, ...) stops the run: its step would count as done."""
    steps = set()
    for file in folder.glob("records-*.jsonl"):
        for record in read_jsonl(file):
            if meta is not None:
                other = {key: (record.get(key), meta.get(key)) for key in CONFIG if record.get(key) != meta.get(key)}
                if other:
                    raise ValueError(f"{file} has step {record['step']} with another configuration "
                                     f"(record, this run): {other}; use another --output")
            steps.add(record["step"])
    return steps


def _write_items(path: Path, items: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "wb") as raw:
        with gzip.open(raw, "wt", encoding="utf-8") as handle:
            json.dump(items, handle)
        raw.flush()
        os.fsync(raw.fileno())
    os.replace(temporary, path)


def run(steps: list[int], output: Path, part: str, evaluate: Callable[[int], dict[str, Any]],
        meta: dict[str, Any], stop_after: float | None = None, clock: Callable[[], float] = time.time) -> None:
    """Evaluate this part's steps that have no record yet, in order."""
    tag = f"p{part.split('/')[0]}"
    records = output / f"records-{tag}.jsonl"
    read_jsonl(records, repair=True)       # only this job writes it: cut a line a killed job left half-written
    done = done_steps(output, meta)
    todo = [step for step in part_of(steps, part) if step not in done]
    print(f"[{tag}] {len(todo)} steps to do", flush=True)
    start, longest = clock(), 0.0
    for step in todo:
        began = clock()
        if stop_after is not None and began - start + 1.5 * longest > stop_after:
            print(f"[{tag}] stopping: the next step would not fit in {stop_after:.0f} s", flush=True)
            return
        record, items = summarize(evaluate(step))
        _write_items(output / "items" / f"step{step}.json.gz", items)
        seconds = clock() - began
        longest = max(longest, seconds)
        append_jsonl(records, {**meta, "step": step, "revision": f"step{step}", "seconds": round(seconds, 1),
                               **record})
        print(f"[{tag}] step {step}: {seconds:.0f} s", flush=True)
    print(f"[{tag}] all steps done", flush=True)


def make_evaluate(args: argparse.Namespace) -> Callable[[int], dict[str, Any]]:
    """evaluate(step): lm-eval's results and samples of one checkpoint on TASKS and ROLLING."""
    import datasets
    import lm_eval.utils
    import torch
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    from transformers import AutoModelForCausalLM, AutoTokenizer

    datasets.config.HF_DATASETS_TRUST_REMOTE_CODE = True      # LogiQA and WikiText are loading scripts
    # lm-eval compiles a Jinja template anew for every document, about 330,000 times per checkpoint, which took
    # most of a step; the templates are the same at every step, so each is compiled once
    lm_eval.utils.env.from_string = functools.lru_cache(maxsize=None)(lm_eval.utils.env.from_string)
    manager = TaskManager()
    loaded = [(manager.load(TASKS), args.batch_size), (manager.load(ROLLING), args.rolling_batch_size)]
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.tokenizer_revision)
    dtype = getattr(torch, args.dtype)
    if args.memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)

    def gold_index(task: Any, doc: dict[str, Any]) -> int:
        """The correct choice as lm-eval's multiple-choice scoring finds it (api/task.py, process_results)."""
        gold = task.doc_to_text(doc) if task.multiple_input else task.doc_to_target(doc)
        return task.doc_to_choice(doc).index(gold) if isinstance(gold, str) else gold

    def evaluate(step: int) -> dict[str, Any]:
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=f"step{step}", torch_dtype=dtype)
        model = model.to(args.device).eval()
        merged: dict[str, Any] = {"results": {}, "groups": {}, "n-shot": {}, "samples": {}}
        for task_dict, batch_size in loaded:
            lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
            out = evaluator.evaluate(lm=lm, task_dict=task_dict, limit=args.limit, bootstrap_iters=1000,
                                     log_samples=True, verbosity="WARNING")
            for name, task in task_dict["tasks"].items():
                if task.OUTPUT_TYPE == "multiple_choice":
                    for sample in out["samples"][name]:
                        sample["gold"] = gold_index(task, sample["doc"])
            for key in merged:
                merged[key].update(out.get(key, {}))
        del model
        torch.cuda.empty_cache()
        return merged

    return evaluate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face repo, e.g. EleutherAI/pythia-160m")
    parser.add_argument("--steps", default="1000:143000:1000")
    parser.add_argument("--part", default="0/1", help="i/n")
    parser.add_argument("--output", required=True)
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--tokenizer-revision", default="main")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rolling-batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--memory-fraction", type=float,
                        help="cap on this process's share of GPU memory, when several parts share one GPU")
    parser.add_argument("--limit", type=int, help="examples per task: only for a smoke test")
    parser.add_argument("--stop-after", type=float, help="seconds; no step starts that would end after it")
    args = parser.parse_args(argv)
    output = Path(args.output)
    with tee_log(output):
        import lm_eval
        import torch
        import transformers

        print(f"{time.strftime('%F %T')} {args.model} part {args.part} -> {output} ({vars(args)})", flush=True)
        meta = {"model": args.model, "dtype": args.dtype, "limit": args.limit, "batch_size": args.batch_size,
                "rolling_batch_size": args.rolling_batch_size, "tokenizer_revision": args.tokenizer_revision,
                "lm_eval": lm_eval.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device}
        run(parse_steps(args.steps), output, args.part, make_evaluate(args), meta, stop_after=args.stop_after)


if __name__ == "__main__":
    main()
