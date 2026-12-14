"""Keep the OLMo downstream evaluations going on Ascend without an open session (Python 3 of the login node, no torch).

The work: for each model of configs/olmo_evals.json, its final model ("main", which the papers report) and its
points, on each task group of GROUPS: A, the log-likelihood tasks (accuracy, bits per byte), before B, the
generation tasks. Every two minutes, in that order (group A of every model first; within a model the final model,
then the points coarse to fine), a unit without a DONE file and without a job gets one once its checkpoint is in
the cache, while the GPUs of my jobs stay within the caps agreed with the RobustDiM session, which shares the
user's limits:
  - preemptible-nextgen (jobs there can be cancelled): at most QUIET_CAP GPUs from Mon 12-14 12:00 to Tue 12-15
    15:00, NIGHT_CAP otherwise; a job submitted before that window gets --deadline at its start, so it never runs
    into it;
  - nextgen: the rest waits there, at most NEXTGEN_CAP GPUs running or pending;
  - never debug-nextgen.
Every job runs with --nice=100, so the RobustDiM session's jobs go first, and is named olmoev-<model>-<point>-<group>.
A unit whose jobs failed FAILS times in a row is left alone (logged). A job cut off resumes where it stopped (see
run_olmo_evals_osc.sh). It stops when every unit of the groups asked for is done. Its log: <root>/logs/drive-olmo-evals.log.

  nohup python3 scripts/drive_olmo_evals_osc.py --groups A >/dev/null 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

from drive_pass_osc import ready

ROOT = Path("/fs/ess/PAS2324/zhu.3944/postdyn_svd")
OUT = Path("/fs/scratch/PAS2324/zhu.3944/olmo-evals")
LOG = ROOT / "logs" / "drive-olmo-evals.log"
GROUPS = {      # the tasks of each paper, without those that run code (OLMo 3's code, code_fim and LBPP)
    "olmo2": {"A": ["core_9mcqa::olmes", "mmlu::olmes", "agi_eval_english:1shot::olmes", "mmlu_pro:mc::none"],
              "B": ["olmo_2_generative::olmes", "gsm8k::olmes", "bbh:cot-v1::olmes", "triviaqa::olmes"]},
    "olmo3": {"A": ["olmo3:base_easy:qa_rc", "olmo3:base_easy:qa_bpb", "olmo3:base_easy:math_bpb",
                    "olmo3:base_easy:code_bpb", "olmo3:base:stem_qa_mc", "olmo3:base:nonstem_qa_mc",
                    "mmlu_pro:mc::olmo3:heldout"],
              "B": ["olmo3:base:gen", "olmo3:base:math", "bbh:cot::olmo3:heldout", "deepmind_math::olmo3:heldout"]},
}
# model -> GPUs (A100 40GB, bf16 weights with room for the KV cache), context length, hours per group A and B
RESOURCES = {"olmo2-1b": (1, 4096, 1, 2), "olmo2-7b": (1, 4096, 2, 3), "olmo2-13b": (2, 4096, 2, 3),
             "olmo2-32b": (4, 4096, 3, 4), "olmo3-7b": (1, 8192, 3, 6), "olmo3-32b": (4, 8192, 4, 8)}
QUIET = (datetime(2026, 12, 14, 12, 0), datetime(2026, 12, 15, 15, 0))      # Eastern, as the login node
QUIET_CAP, NIGHT_CAP, NEXTGEN_CAP = 6, 48, 24
FAILS = 3


def say(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(time.strftime("%m-%d %H:%M:%S ") + message + "\n")


def units(plan: dict, groups: list[str]) -> list[dict]:
    """Every (model, checkpoint, group), in the order of priority."""
    found = []
    for group in groups:
        for name, model in plan["models"].items():
            points = [{"label": "final", **model["final"]}]
            count = len(model["points"])
            order = [0, count - 1] + [i for stride in (16, 8, 4, 2, 1) for i in range(0, count, stride)]
            for i in dict.fromkeys(order):      # coarse to fine, each once
                point = model["points"][i]
                points.append({"label": f"s{point['step']}", "repo": point["repo"], "revision": point["revision"]})
            for point in points:
                found.append({"model": name, "suite": model["suite"], "group": group, **point,
                              "job": f"olmoev-{name}-{point['label']}-{group}",
                              "out": OUT / name / point["revision"] / group})
    return found


def my_jobs() -> dict[str, tuple[str, str, int]]:
    """name -> (partition, state, GPUs) of my olmoev- jobs on Ascend."""
    lines = subprocess.run(["squeue", "-h", "-u", "xzascc3944", "-o", "%j|%P|%T|%b"], capture_output=True,
                           text=True, check=True).stdout.splitlines()
    jobs = {}
    for line in lines:
        name, partition, state, tres = line.split("|")
        if name.startswith("olmoev-") and "gpu" in tres:
            jobs[name] = (partition, state, int(tres.rsplit(":", 1)[-1]))
    return jobs


def failures(unit: dict, logs: Path = ROOT / "logs") -> int:
    """Jobs of the unit in a row that failed: their logs, newest first, until one that finished; a job the
    scheduler cancelled does not count."""
    count = 0
    for log in sorted(logs.glob(f"{unit['job']}-*.out"), key=lambda f: f.stat().st_mtime, reverse=True):
        if "=== done" in log.read_text(errors="replace"):
            break
        error = log.with_suffix(".err")
        # slurmstepd's "*** JOB n ... CANCELLED AT ... DUE TO PREEMPTION / TIME LIMIT ***": not the unit's fault
        if error.exists() and "CANCELLED AT" in error.read_text(errors="replace"):
            continue
        count += 1
    return count


def partition_for(gpus: int, used: dict[str, int], now: datetime, hours: float) -> tuple[str, list[str]] | None:
    """The partition and extra sbatch options of a new job of `gpus` GPUs, or None while every cap is full."""
    quiet = QUIET[0] <= now < QUIET[1]
    cap = QUIET_CAP if quiet else NIGHT_CAP
    if used.get("preemptible-nextgen", 0) + gpus <= cap:
        if quiet or now + timedelta(hours=hours) <= QUIET[0] or now >= QUIET[1]:
            return "preemptible-nextgen", []
        if QUIET[0] - now >= timedelta(minutes=45):      # runs until the quiet window, then is cut off
            return "preemptible-nextgen", [f"--deadline={QUIET[0]:%Y-%m-%dT%H:%M:%S}", "--time-min=0:30:00"]
    if used.get("nextgen", 0) + gpus <= NEXTGEN_CAP:
        return "nextgen", []
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", default="A", help="comma-separated: A, B or A,B")
    parser.add_argument("--models", default=None, help="comma-separated; all of configs/olmo_evals.json if left out")
    args = parser.parse_args()
    plan = json.loads((ROOT / "code" / "configs" / "olmo_evals.json").read_text())
    if args.models:
        plan["models"] = {name: plan["models"][name] for name in args.models.split(",")}
    work = units(plan, args.groups.split(","))
    given_up: set[str] = set()
    say(f"driver started: groups {args.groups}, {len(work)} units")
    while True:
        jobs = my_jobs()
        used: dict[str, int] = {}
        for partition, _, gpus in jobs.values():
            used[partition] = used.get(partition, 0) + gpus
        left = 0
        for unit in work:
            if (unit["out"] / "DONE").exists() or unit["job"] in given_up:
                continue
            left += 1
            if unit["job"] in jobs or not ready(unit):
                continue
            if failures(unit) >= FAILS:
                given_up.add(unit["job"])
                say(f"{unit['job']}: {FAILS} failed jobs in a row; left alone")
                continue
            gpus, length, *hours = RESOURCES[unit["model"]]
            hour = hours["AB".index(unit["group"])]
            chosen = partition_for(gpus, used, datetime.now(), hour)
            if chosen is None:
                break      # every cap is full: the units after this one wait too, so the order holds
            partition, extra = chosen
            command = ["sbatch", "--parsable", f"--partition={partition}", f"--gpus-per-node={gpus}",
                       f"--cpus-per-task={8 * gpus}", f"--time={hour}:00:00", "--nice=100", f"--job-name={unit['job']}",
                       *extra, "scripts/run_olmo_evals_osc.sh", unit["repo"], unit["revision"], str(unit["out"]),
                       str(length), *GROUPS[unit["suite"]][unit["group"]]]
            done = subprocess.run(command, cwd=ROOT / "code", capture_output=True, text=True)
            if done.returncode:
                say(f"{unit['job']}: sbatch failed: {done.stderr.strip()[-300:]}")
                break
            used[partition] = used.get(partition, 0) + gpus
            jobs[unit["job"]] = (partition, "PENDING", gpus)
            say(f"{unit['job']}: job {done.stdout.strip()} on {partition} ({gpus} GPU)")
        if left == 0:
            say("all units done")
            return
        (ROOT / "logs" / "drive-olmo-evals.alive").touch()
        time.sleep(120)


if __name__ == "__main__":
    main()
