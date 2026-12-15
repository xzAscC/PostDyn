"""Collect the OLMES results of the OLMo evaluations into one JSONL file per model.

Reads <out>/<model>/<revision>/<group>/task-*-metrics.json, the files run_olmo_evals_osc.sh leaves, and writes
<results>/<model>.jsonl: one line per checkpoint and task with the model, revision, step and tokens (from
configs/olmo_evals.json; the final model "main" has neither), group, task name and alias, number of instances,
OLMES's batch size of the run that made the task's result ("1" or "auto": the tasks of group B run with "auto"
since 12-15 04:44, those done before with 1; see drive_olmo_evals_osc.job_env; None if the metrics file has no
compute_config), and every metric OLMES reports (primary_score, acc_raw, acc_per_char, bits_per_byte_corr,
exact_match, ...), except the log-likelihood columns of the multiple-choice tasks with letter answers (":mc" in
the task name or alias): those are scored from the top 20 next tokens (olmes_local.py), and an answer outside
them reads -999.
Each model's file is written from that model's folder alone, so collecting one model never touches another's.

  python3 scripts/collect_olmo_evals.py /fs/scratch/PAS2324/zhu.3944/olmo-evals results/olmo-evals [--models olmo2-7b]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROM_LOGITS = ("sum_logits_corr", "logits_per_token_corr", "logits_per_char_corr", "bits_per_byte_corr", "acc_uncond")


def rows(folder: Path, model: dict) -> list[dict]:
    """The results of one model's folder, sorted by step (the final model last), group and task."""
    where = {p["revision"]: p for p in model["points"]}
    found = []
    for path in sorted(folder.glob("*/*/task-*-metrics.json")):
        group, revision = path.parent.name, path.parent.parent.name
        result = json.loads(path.read_text())
        point = where.get(revision, {})
        config = result.get("task_config", {})
        alias = config.get("metadata", {}).get("alias", result["task_name"])
        metrics = result["metrics"]
        batch = result.get("compute_config", {}).get("batch_size")
        if ":mc" in result["task_name"] or ":mc" in alias:
            metrics = {k: v for k, v in metrics.items() if k not in FROM_LOGITS}
        found.append({"revision": revision, "step": point.get("step"), "tokens": point.get("tokens"),
                      "group": group, "task": result["task_name"], "alias": alias,
                      "instances": result.get("num_instances"), "batch_size": None if batch is None else str(batch),
                      **metrics})
    return sorted(found, key=lambda r: (r["step"] is None, r["step"] or 0, r["group"], r["task"]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--models", default=None, help="comma-separated; every model with a folder if left out")
    parser.add_argument("--plan", type=Path, default=ROOT / "configs" / "olmo_evals.json")
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text())["models"]
    names = args.models.split(",") if args.models else [n for n in plan if (args.out / n).is_dir()]
    args.results.mkdir(parents=True, exist_ok=True)
    for name in names:
        found = rows(args.out / name, plan[name])
        (args.results / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in found))
        print(f"{name}: {len(found)} results, {len({r['revision'] for r in found})} checkpoints")


if __name__ == "__main__":
    main()
