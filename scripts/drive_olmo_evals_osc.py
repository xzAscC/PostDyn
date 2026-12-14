"""Keep the OLMo downstream evaluations going on OSC without an open session (Python 3 of the login node, no torch).

The work: for each model of configs/olmo_evals.json, its final model ("main", which the papers report) and its
points, on each task group of GROUPS: A, the log-likelihood tasks (accuracy, bits per byte), before B, the
generation tasks. Every two minutes, in that order (group A of every model first; the models take turns, the
final models first, then each model's points coarse to fine), a unit without a DONE file and without a job gets one once its checkpoint is in
the cache, while the GPUs of my jobs stay within the caps agreed with the RobustDiM session, which shares the
user's limits. The 7B and 13B models run on Ascend (A100 40GB, two or three per node):
  - preemptible-nextgen (jobs there can be cancelled): at most QUIET_CAP GPUs from Mon 12-14 12:00 to Tue 12-15
    15:00, NIGHT_CAP otherwise; a job submitted before that window gets --deadline at its start, so it never runs
    into it;
  - nextgen: the rest waits there, at most NEXTGEN_CAP GPUs running or pending;
  - never debug-nextgen.
The 32B models do not fit one A100 with room for the KV cache, and their tensor parallelism must divide 8 KV
heads, which a node of three A100 does not allow; they run on one H100 (94GB) of Cardinal's debug partition, in
jobs of one hour (its limit, CARDINAL_CAP jobs at a time; Cardinal's gpu partition waits until late December),
each continuing where the last stopped. The RobustDiM session does not use Cardinal.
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
# model -> cluster, GPUs (bf16 weights with room for the KV cache), context length, hours per group A and B
RESOURCES = {"olmo2-1b": ("ascend", 1, 4096, 1, 2), "olmo2-7b": ("ascend", 1, 4096, 2, 3),
             "olmo2-13b": ("ascend", 2, 4096, 2, 3), "olmo2-32b": ("cardinal", 1, 4096, 1, 1),
             "olmo3-7b": ("ascend", 1, 8192, 3, 6), "olmo3-32b": ("cardinal", 1, 8192, 1, 1)}
QUIET = (datetime(2026, 12, 14, 12, 0), datetime(2026, 12, 15, 15, 0))      # Eastern, as the login node
QUIET_CAP, NIGHT_CAP, NEXTGEN_CAP, CARDINAL_CAP = 6, 48, 24, 4
FAILS = 3


def say(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(time.strftime("%m-%d %H:%M:%S ") + message + "\n")


def units(plan: dict, groups: list[str]) -> list[dict]:
    """Every (model, checkpoint, group), in the order of priority: per group, the models take turns (their final
    models first, then each model's first point coarse to fine, then each model's second, ...), so that every model
    has its curve over the whole run early and gains points from there."""
    found = []
    for group in groups:
        queues = []
        for name, model in plan["models"].items():
            count = len(model["points"])
            order = [0, count - 1] + [i for stride in (16, 8, 4, 2, 1) for i in range(0, count, stride)]
            points = [{"label": "final", **model["final"]}] + [
                {"label": f"s{model['points'][i]['step']}", "repo": model["points"][i]["repo"],
                 "revision": model["points"][i]["revision"]} for i in dict.fromkeys(order)]      # each once
            queues.append([{"model": name, "suite": model["suite"], "group": group, **point,
                            "job": f"olmoev-{name}-{point['label']}-{group}",
                            "out": OUT / name / point["revision"] / group} for point in points])
        for rank in range(max(map(len, queues))):
            found += [queue[rank] for queue in queues if rank < len(queue)]
    return found


def my_jobs(listing: dict[str, list[str]] | None = None) -> dict[str, tuple[str, str, int]]:
    """name -> ("<cluster>:<partition>", state, GPUs) of my olmoev- jobs with GPUs on Ascend and Cardinal
    (squeue -h names no cluster, so one call per cluster)."""
    if listing is None:
        listing = {cluster: subprocess.run(["squeue", "-M", cluster, "-h", "-u", "xzascc3944", "-o", "%j|%P|%T|%b"],
                                           capture_output=True, text=True, check=True).stdout.splitlines()
                   for cluster in ("ascend", "cardinal")}
    jobs = {}
    for cluster, lines in listing.items():
        for line in lines:
            if line.count("|") != 3:
                continue
            name, partition, state, tres = line.split("|")
            if name.startswith("olmoev-") and "gpu" in tres:      # "gres/gpu:2", "gres:gpu:a100:2", ...
                jobs[name] = (f"{cluster}:{partition}", state, int(tres.rsplit(":", 1)[-1]))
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


def partition_for(cluster: str, gpus: int, used: dict[str, int], now: datetime,
                  hours: float) -> tuple[str, list[str]] | None:
    """The "<cluster>:<partition>" and extra sbatch options of a new job of `gpus` GPUs, or None while every
    cap is full."""
    if cluster == "cardinal":
        return ("cardinal:debug", []) if used.get("cardinal:debug", 0) + gpus <= CARDINAL_CAP else None
    quiet = QUIET[0] <= now < QUIET[1]
    cap = QUIET_CAP if quiet else NIGHT_CAP
    if used.get("ascend:preemptible-nextgen", 0) + gpus <= cap:
        if quiet or now + timedelta(hours=hours) <= QUIET[0] or now >= QUIET[1]:
            return "ascend:preemptible-nextgen", []
        if QUIET[0] - now >= timedelta(minutes=45):      # runs until the quiet window, then is cut off
            return "ascend:preemptible-nextgen", [f"--deadline={QUIET[0]:%Y-%m-%dT%H:%M:%S}", "--time-min=0:30:00"]
    if used.get("ascend:nextgen", 0) + gpus <= NEXTGEN_CAP:
        return "ascend:nextgen", []
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", default="A", help="comma-separated: A, B or A,B")
    parser.add_argument("--models", default=None,
                        help="comma-separated, in the order of their turns; all of configs/olmo_evals.json if left out")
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
        left, full = 0, set()      # full: clusters where every cap is full or sbatch refused, until the next round
        for unit in work:
            if (unit["out"] / "DONE").exists() or unit["job"] in given_up:
                continue
            left += 1
            cluster, gpus, length, *hours = RESOURCES[unit["model"]]
            if cluster in full or unit["job"] in jobs or not ready(unit):
                continue
            if failures(unit) >= FAILS:
                given_up.add(unit["job"])
                say(f"{unit['job']}: {FAILS} failed jobs in a row; left alone")
                continue
            hour = hours["AB".index(unit["group"])]
            chosen = partition_for(cluster, gpus, used, datetime.now(), hour)
            if chosen is None:
                full.add(cluster)      # the units after this one on that cluster wait too, so the order holds
                continue
            where, extra = chosen
            partition = where.split(":")[1]
            command = ["sbatch", "--parsable", f"--clusters={cluster}", f"--partition={partition}",
                       f"--gpus-per-node={gpus}",
                       f"--cpus-per-task={8 * gpus}", f"--time={hour}:00:00", "--nice=100", f"--job-name={unit['job']}",
                       *extra, "scripts/run_olmo_evals_osc.sh", unit["repo"], unit["revision"], str(unit["out"]),
                       str(length), *GROUPS[unit["suite"]][unit["group"]]]
            done = subprocess.run(command, cwd=ROOT / "code", capture_output=True, text=True)
            if done.returncode:
                say(f"{unit['job']}: sbatch failed: {done.stderr.strip()[-300:]}")
                full.add(cluster)
                continue
            used[where] = used.get(where, 0) + gpus
            jobs[unit["job"]] = (where, "PENDING", gpus)
            say(f"{unit['job']}: job {done.stdout.strip()} on {where} ({gpus} GPU)")
        if left == 0:
            say("all units done")
            return
        (ROOT / "logs" / "drive-olmo-evals.alive").touch()
        time.sleep(120)


if __name__ == "__main__":
    main()
