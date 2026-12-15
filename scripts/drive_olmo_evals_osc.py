"""Keep the OLMo downstream evaluations going on OSC without an open session (Python 3 of the login node, no torch).

The work: for each model of configs/olmo_evals.json, its final model ("main", which the papers report) and its
points, on each task group of GROUPS: A, the log-likelihood tasks (accuracy, bits per byte), before B, the
generation tasks. Every two minutes, in that order (the final models first, group A then B; then the points of group
A of every model, then B, the models taking turns, each model's points coarse to fine; the points of the models
in LAST after all of these, group B first), a unit without a DONE file and without a job gets one once its
checkpoint is in the cache, while the GPUs of my jobs stay within the caps agreed with the RobustDiM session, which
shares the user's limits. The points of group A of the 1B, 7B and 13B models run on Ascend (A100 40GB, two or three
per node), their final models and their points of group B on Cardinal's debug (below; see placements):
  - preemptible-nextgen (jobs there can be cancelled): at most QUIET_CAP GPUs from Mon 12-14 12:00 to Tue 12-15
    15:00 and whenever another job of the user (the RobustDiM session's) is there, NIGHT_CAP otherwise; every job
    submitted there before that window gets --deadline at its start, so that it never runs or waits into it;
  - nextgen: the rest waits there, at most NEXTGEN_CAP GPUs running or pending;
  - never debug-nextgen;
  - at most ASCEND_CAP GPUs in all, the weight passes (olmoev-pass-*) included.
The 32B models do not fit one A100 with room for the KV cache, and their tensor parallelism must divide 8 KV
heads, which a node of three A100 does not allow; they run on one H100 (94GB) of Cardinal's debug partition, in
jobs of one hour (its limit, CARDINAL_CAP jobs at a time; Cardinal's gpu partition waits until late December),
each continuing where the last stopped, taking turns there with the final models and the points of group B of the
smaller models (since 12-15). The RobustDiM session does not use Cardinal. Cardinal's debug QOS runs two
jobs of a user at a time, too few for 31 points of two 32B models: when it is full, a 32B unit (a final model
always) runs on Ascend's preemptible-quad (A100 80GB, four per node, NVLink) on two GPUs (tensor parallel), at most
QUAD_CAP GPUs (agreed with the RobustDiM session on 12-14, which may run there too; never quad or debug-quad, whose
jobs would cancel its).
Every job runs with --nice=nice(...) (100, or POINT_NICE for a point; at least 100, so the RobustDiM session's jobs go
first) and is named olmoev-<model>-<point>-<group>.
A final model's jobs never go to preemptible-nextgen, where no job started on 12-14 from 12:00 (the RobustDiM
session's waited there from 05:28).
A unit whose jobs failed FAILS times in a row is left alone (logged); a job cut off at its time limit without a
new task result counts as failed too, so that a task longer than a job is not tried forever. A job cut off
resumes where it stopped (see run_olmo_evals_osc.sh). It stops when every unit of the groups asked for is done,
or at --stop (STOP, the deadline of the results, if left out); one driver at a time. Its log:
<root>/logs/drive-olmo-evals.log.

  nohup python3 scripts/drive_olmo_evals_osc.py --groups A,B --stop 2026-12-18T18:00 >/dev/null 2>&1 &
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from drive_pass_osc import ready, snapshot

ROOT = Path("/fs/ess/PAS2324/zhu.3944/postdyn_svd")
OUT = Path("/fs/scratch/PAS2324/zhu.3944/olmo-evals")
LOG = ROOT / "logs" / "drive-olmo-evals.log"
# The tasks of each paper, without those that run code (OLMo 3's code, code_fim and LBPP) and without OLMo 3's
# Deepmind Math (deepmind_math::olmo3:heldout): its prompts are chat messages (use_chat_format), and the base model's
# tokenizer has no chat template, so OLMES stops at it ("Tokenizer does not have chat_template!", 12-15). Neither the
# paper nor OLMES says which template AI2 used for the base models; on the final OLMo 3 7B OLMES's "basic_answer"
# scored 0 (the five examples answer with a bare answer, the model too, and the score wants "Therefore, the final
# answer is ...") and "olmo" ran on into new turns, against 23.7 on the card. The user chose on 12-15 to leave it out
# for OLMo 3 and say so with the results. It came last in group B, so the results of the tasks before it stand.
GROUPS = {
    "olmo2": {"A": ["core_9mcqa::olmes", "mmlu::olmes", "agi_eval_english:1shot::olmes", "mmlu_pro:mc::none"],
              "B": ["olmo_2_generative::olmes", "gsm8k::olmes", "bbh:cot-v1::olmes", "triviaqa::olmes"]},
    "olmo3": {"A": ["olmo3:base_easy:qa_rc", "olmo3:base_easy:qa_bpb", "olmo3:base_easy:math_bpb",
                    "olmo3:base_easy:code_bpb", "olmo3:base:stem_qa_mc", "olmo3:base:nonstem_qa_mc",
                    "mmlu_pro:mc::olmo3:heldout"],
              "B": ["olmo3:base:gen", "olmo3:base:math", "bbh:cot::olmo3:heldout"]},
}
# Base Easy of OLMo 3 holds five gen2mc:xlarge tasks (CoQA, DROP, Jeopardy, NaturalQs and SQuAD as multiple choice,
# all their documents), in RC and in BPB form: over ten A100-hours per 7B checkpoint, and DROP alone (three hours)
# outlasts a job; HellaSwag in full (80k requests, its unconditioned ones included) would likely outlast a one-hour
# job of a 32B model (estimated from DROP, not measured). These twelve tasks run on
# a fixed random sample of XLARGE_LIMIT documents (OLMES's random_subsample_seed, 1234: the same documents at every
# checkpoint, the final models' included, and for RC and BPB). The paper's Base Main scores, which the final models
# reproduce, come from other suites (stem_qa_mc, nonstem_qa_mc, gen, ...), which run in full. The lists are the two
# suites in the order OLMES expands them (Python sets) under PYTHONHASHSEED=0 (run_olmo_evals_osc.sh), so that task
# numbers stay those of the suite names.
XLARGE_LIMIT = 1000
SAMPLED = {"hellaswag:rc::olmes:full", "hellaswag:rc:bpb::olmes:full"}      # besides every ...:xlarge
QA_RC = ["mmlu:rc::olmes", "sciriff_yesno:rc::olmes", "sciq:rc::olmo3", "jeopardy:rc::gen2mc:xlarge", "medmcqa:rc::none",
         "arc:rc::olmes:full", "drop:rc::gen2mc:xlarge", "lab_bench_dbqa", "coqa:rc::gen2mc:xlarge",
         "winogrande:rc::olmes:full", "piqa:rc::olmes:full", "basic_skills:rc::olmes", "lambada", "csqa:rc::olmes:full",
         "hellaswag:rc::olmes:full", "qasper_yesno:rc::olmes", "lab_bench_protocolqa", "naturalqs:rc::gen2mc:xlarge",
         "socialiqa:rc::olmes:full", "medqa_en:rc::none", "squad:rc::gen2mc:xlarge"]
QA_BPB = ["drop:rc:bpb::gen2mc:xlarge", "arc:rc:bpb::olmes:full", "lab_bench_protocolqa:bpb", "sciriff_yesno:rc:bpb::olmes",
          "sciq:rc:bpb::olmo3", "lab_bench_dbqa:bpb", "basic_skills:rc:bpb::olmes", "socialiqa:rc:bpb::olmes:full",
          "qasper_yesno:rc:bpb::olmes", "winogrande:rc:bpb::olmes:full", "coqa:rc:bpb::gen2mc:xlarge",
          "csqa:rc:bpb::olmes:full", "squad:rc:bpb::gen2mc:xlarge", "hellaswag:rc:bpb::olmes:full", "mmlu:rc:bpb::olmes",
          "jeopardy:rc:bpb::gen2mc:xlarge", "medqa_en:rc:bpb::none", "piqa:rc:bpb::olmes:full", "lambada:bpb",
          "naturalqs:rc:bpb::gen2mc:xlarge", "medmcqa:rc:bpb::none"]


def sampled(names: list[str]) -> list[str]:
    """The xlarge tasks and SAMPLED as OLMES task specs with a limit (the alias kept, as with the task's name)."""
    return [json.dumps({"task_name": n, "limit": XLARGE_LIMIT, "metadata": {"alias": n}})
            if n.endswith(":xlarge") or n in SAMPLED else n for n in names]


# OLMo 3's math suite samples 8 answers per GSM8K and GSM-Symbolic problem and 4 per MATH problem; its pass@1 is
# their mean accuracy. That is about 25 GPU-hours per 7B checkpoint and 70 per 32B (12-14: GSM8K's 10,552
# generations took 3.5 hours on one A100 for the 7B final model, 2.06 s each on two for the 32B), and one
# GSM-Symbolic task of 40,000 generations outlasts any job. One answer per problem estimates the same pass@1, with
# more variance; the alias says n1. MATH: olmo3:base:math in the order OLMES expands it, so that task numbers stay.
MATH = (["gsm8k::olmo3:n8:v2"] + [f"gsm_symbolic{part}::olmo3:n8:v2" for part in ("", ":p1", ":p2")]
        + [f"minerva_math_{kind}::olmes:n4:v2" for kind in ("algebra", "counting_and_probability", "geometry",
                                                           "intermediate_algebra", "number_theory", "prealgebra",
                                                           "precalculus")])


def once(names: list[str]) -> list[str]:
    """Sampling tasks as OLMES task specs with one answer per problem."""
    return [json.dumps({"task_name": n, "generation_kwargs": {"repeats": 1},
                        "metric_kwargs": {"pass_at_ks": [1], "maj_at_ks": [1]},
                        "metadata": {"alias": n.replace(":n8:", ":n1:").replace(":n4:", ":n1:")}}) for n in names]


SAMPLED_GROUPS = {"olmo3": {"A": sampled(QA_RC) + sampled(QA_BPB) + GROUPS["olmo3"]["A"][2:],
                            "B": GROUPS["olmo3"]["B"][:1] + once(MATH) + GROUPS["olmo3"]["B"][2:]}}


def tasks(unit: dict) -> list[str]:
    """The task arguments of a unit: those of SAMPLED_GROUPS, if any, else of GROUPS."""
    return SAMPLED_GROUPS.get(unit["suite"], {}).get(unit["group"], GROUPS[unit["suite"]][unit["group"]])


# model -> cluster, GPUs (bf16 weights with room for the KV cache), context length, hours per group A and B
RESOURCES = {"olmo2-1b": ("ascend", 1, 4096, 1, 2), "olmo2-7b": ("ascend", 1, 4096, 2, 3),
             "olmo2-13b": ("ascend", 1, 4096, 4, 6), "olmo2-32b": ("cardinal", 1, 4096, 1, 1),
             "olmo3-7b": ("ascend", 1, 8192, 3, 6), "olmo3-32b": ("cardinal", 1, 8192, 1, 1)}
# OLMo 2 13B on one A100 40GB (two hung at NCCL's start on nextgen, 12-14): a fixed share of the GPU and steps of at
# most 4096 tokens, which leave room for its KV cache (see olmes_local.py); tested on 12-14 with the longest prompts
# (MMLU European history, about 3,500 tokens, RC): 7.4 GiB of KV cache, no OOM
MEMORY = {"olmo2-13b": "0.86:4096"}
# model -> GPUs, hours per group A and B on preemptible-quad, when its RESOURCES cluster is full
QUAD = {"olmo2-32b": (2, 4, 4), "olmo3-32b": (2, 4, 4)}
# Models whose points wait for every other unit. The two 32B models share Cardinal and preemptible-quad, too few
# GPUs for both by the deadline (12-14: an OLMo 3 32B unit takes 15-20 job hours, one of OLMo 2 32B about 3); the
# user chose on 12-14 to finish OLMo 2 32B first (done 12-15 09:20). Their points of group B come before those of
# group A (since 12-15 09:30), on preemptible-quad alone: with OLMES's batch size "auto" (job_env) a unit of group B
# is estimated to fit one job of four hours there (2-4 hours; its math and BBH measured at about one hour on the
# final model), while one of group A (log-likelihood, batch size 1) takes 15-20 job hours, more than is left before
# the deadline of the results; on Cardinal's one-hour jobs HellaSwag alone (80,000 requests) may not fit.
LAST = {"olmo3-32b"}
QUIET = (datetime(2026, 12, 14, 12, 0), datetime(2026, 12, 15, 15, 0))      # Eastern, as the login node
# nextgen: 24 filled with running jobs within two hours of the start (12-14), with few pending; jobs there start in
# the order of their age, so a unit in the queue early runs early. Ascend's per-user limit, 96 GPUs, is shared with
# the RobustDiM session: ASCEND_CAP bounds all of this driver's Ascend jobs (weight passes named olmoev-* included),
# whatever the partition caps allow; 60 while that session ran about 20 there, 76 since 12-14 13:40, when it moved
# all but 2 to Pitzer, 88 (and QUAD_CAP 16, from 8) from 15:00, when none of its jobs ran there, and 90 (96 less its 6)
# and QUAD_CAP 8 from 16:10, when it came back to preemptible-quad with three 2-GPU jobs and nothing else on Ascend,
# and QUAD_CAP 16 again since 16:40, once those were running (16:34; back to 8 before it submits more there;
# ASCEND_CAP stays 90, so that its 6 GPUs are free for its jobs if they are preempted).
# Cardinal's debug runs two jobs of a user at a time (QOS cardinal-debug); CARDINAL_CAP, 5 since 12-15 (4 before), is
# room for the three final models on Ascend with two points while those end (since 12-15 06:10 the points of group B
# of the 1B, 7B, 13B and OLMo 2 32B models take turns there in the order of units(), two running and three waiting).
QUIET_CAP, NIGHT_CAP, NEXTGEN_CAP, CARDINAL_CAP, ASCEND_CAP, QUAD_CAP = 6, 48, 64, 5, 90, 16
STOP = datetime(2026, 12, 15, 18, 0)        # the user asked on 12-15 to keep running past it: --stop
# --nice of a point's job. A job's priority on Ascend is 1.5e8 plus about 1,390 an hour of age (and the fair share, 0
# for the account since 12-14, about 5e7 for many others), on Cardinal's debug 2.5e8 plus the same age: my jobs start in
# the order of their age, and a final model's job, submitted again after its time limit, waited behind every older
# point (12-15 01:50: OLMo 2 7B's group B two hours, behind 13 points). 100,000 is three days of age; final models keep
# 100.
POINT_NICE = 100_000
# cores a GPU of a job of group A and B, and with them its memory (see job_env)
CPUS = {"A": 8, "B": 16}


def nice(label: str) -> int:
    """The --nice of a unit's job."""
    return 100 if label == "final" else POINT_NICE


FAILS = 3


def say(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(time.strftime("%m-%d %H:%M:%S ") + message + "\n")


def units(plan: dict, groups: list[str]) -> list[dict]:
    """Every (model, checkpoint, group), in the order of priority: the final models of every group (which the papers
    report, so that both groups of them are there early), then per group the points, the models taking turns (each
    model's first point coarse to fine, then each model's second, ...), so that every model has its curve over the
    whole run early and gains points from there; the points of a model in LAST come after all other units, group B
    before group A."""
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
    finals = [u for u in found if u["label"] == "final"]
    points = [u for u in found if u["label"] != "final"]
    last = [u for u in points if u["model"] in LAST]
    return (finals + [u for u in points if u["model"] not in LAST] + [u for u in last if u["group"] == "B"]
            + [u for u in last if u["group"] != "B"])


def my_jobs(listing: dict[str, list[str]] | None = None) -> tuple[dict[str, tuple[str, str, int]], set[str]]:
    """name -> ("<cluster>:<partition>", state, GPUs) of my olmoev- jobs with GPUs on Ascend and Cardinal, and the
    "<cluster>:<partition>" where the user's other jobs are (squeue -h names no cluster, so one call per cluster)."""
    if listing is None:
        listing = {cluster: subprocess.run(["squeue", "-M", cluster, "-h", "-u", "xzascc3944", "-o", "%j|%P|%T|%b"],
                                           capture_output=True, text=True, check=True, timeout=60).stdout.splitlines()
                   for cluster in ("ascend", "cardinal")}
    jobs, others = {}, set()
    for cluster, lines in listing.items():
        for line in lines:
            if line.count("|") != 3:
                continue
            name, partition, state, tres = line.split("|")
            if not name.startswith("olmoev-"):      # a pending job names every partition it may start in
                others.update(f"{cluster}:{p}" for p in partition.split(","))
            elif "gpu" in tres:      # "gres/gpu:2", "gres:gpu:a100:2", ...
                jobs[name] = (f"{cluster}:{partition}", state, int(tres.rsplit(":", 1)[-1]))
    return jobs, others


def failures(unit: dict, logs: Path = ROOT / "logs") -> int:
    """Jobs of the unit in a row that failed: their logs, newest first, until one that finished or was cut off at
    its time limit after it added a task result (its first line names the results it found, metrics=N; the next
    job's line, or the folder, those it left). A job the scheduler or I cancelled does not count."""
    count = 0
    after = len(list(unit["out"].glob("task-*-metrics.json")))
    for log in sorted(logs.glob(f"{unit['job']}-*.out"), key=lambda f: f.stat().st_mtime, reverse=True):
        text = log.read_text(errors="replace")
        if "=== done" in text:
            break
        found = re.search(r"metrics=(\d+)", text)
        before = int(found.group(1)) if found else None
        error = log.with_suffix(".err")
        # slurmstepd: "*** JOB n ON node CANCELLED AT time DUE TO TIME LIMIT / DUE TO PREEMPTION / DUE to SIGNAL ***",
        # or without a reason when I cancel it with scancel
        cut = re.search(r"CANCELLED AT \S+(?: DUE (?:TO|to) ([A-Za-z ]+))?", error.read_text(errors="replace")) \
            if error.exists() else None
        if cut is None:
            count += 1
        elif (cut.group(1) or "").startswith("TIME LIMIT") and before is not None:
            if after > before:
                break
            count += 1
        if before is not None:
            after = before
    return count


def ready_for_eval(unit: dict) -> bool:
    """Weights complete (as for the weight pass) and the tokenizer there, which vLLM needs."""
    folder = snapshot(unit["repo"], unit["revision"])
    return ready(unit) and folder is not None and (folder / "tokenizer_config.json").exists()


def job_env(env: dict[str, str], model: str, group: str = "A") -> dict[str, str]:
    """The environment of a job of the model and group: the driver's, with OLMOEV_MEMORY where MEMORY names the model,
    and for group B OLMOEV_BATCH=auto. OLMES's default batch size, 1, hands vLLM one prompt at a time; with "auto"
    it hands it all requests of a task, which vLLM batches as its memory allows (since 12-15: OLMo 3 7B's
    GSM-Symbolic ran at 1 to 2 prompts a second on an H100). Group A keeps 1. Group B of OLMo 3 has log-likelihood
    tasks too (olmo3:base:gen: HellaSwag and Winogrande RC xlarge, LAMBADA, basic skills): with "auto", vLLM keeps
    the prompt log-probabilities of all of a task's requests in host memory until it returns them (HellaSwag: 80,000
    requests, about 12-15 GB), so a job of group B has CPUS["B"] cores a GPU, and with them memory (Ascend nextgen
    gives 4,027 MB a core)."""
    found = {**env, "OLMOEV_MEMORY": MEMORY[model]} if model in MEMORY else dict(env)
    if group == "B":
        found["OLMOEV_BATCH"] = "auto"
    return found


def placements(model: str, group: str, label: str = "") -> list[tuple[str, int, int]]:
    """(cluster, GPUs, hours) where a unit of the model and group may run, in order: RESOURCES, then QUAD. A final
    model of QUAD runs on quad alone: its jobs of four hours there go further than Cardinal's of one, between
    which it waits about as long (12-14: OLMo 3 32B's final model had 91 of 276 tasks after ten hours). A final
    model on Ascend runs on Cardinal's debug alone, an H100 for an hour: there my next job starts when one of my two
    ends (its limit), while on nextgen, full with accounts of a higher fair share, Slurm expected the three such jobs
    pending on 12-15 at 03:20 to start at 11:30, 20:00 and 20:00, and a new one on 12-17; a final model's job sent
    there would stay there. The points of group B of the models on Ascend run on Cardinal's debug alone too, since
    12-15 06:10: none of my jobs had run on nextgen since 01:00, and with OLMES's batch size "auto" (job_env) a unit
    of OLMo 2's group B takes minutes on an H100 (OLMo 2 13B's final model: 16 tasks, BBH and TriviaQA, in ten
    minutes), one of OLMo 3 7B's about two jobs. A task longer than a job there has no other placement: three jobs
    without a new result and the unit is left alone."""
    cluster, gpus, _, *hours = RESOURCES[model]
    if cluster == "ascend" and (label == "final" or group == "B"):
        return [("cardinal", gpus, 1)]
    found = [(cluster, gpus, hours["AB".index(group)])]
    if model in QUAD:
        quad_gpus, *quad_hours = QUAD[model]
        quad = ("quad", quad_gpus, quad_hours["AB".index(group)])
        found = [quad] if label == "final" or (model in LAST and group == "B") else found + [quad]
    return found


def partition_for(cluster: str, gpus: int, used: dict[str, int], now: datetime, hours: float,
                  shared: bool = False, final: bool = False) -> tuple[str, list[str]] | None:
    """The "<cluster>:<partition>" and extra sbatch options of a new job of `gpus` GPUs on `cluster` (a placement:
    "ascend", "cardinal" or "quad", Ascend's preemptible-quad), or None while every
    cap is full."""
    if cluster == "cardinal":
        return ("cardinal:debug", []) if used.get("cardinal:debug", 0) + gpus <= CARDINAL_CAP else None
    if sum(n for name, n in used.items() if name.startswith("ascend:")) + gpus > ASCEND_CAP:
        return None
    if cluster == "quad":
        return ("ascend:preemptible-quad", []) if used.get("ascend:preemptible-quad", 0) + gpus <= QUAD_CAP else None
    quiet = QUIET[0] <= now < QUIET[1]
    cap = QUIET_CAP if quiet or shared else NIGHT_CAP
    if not final and used.get("ascend:preemptible-nextgen", 0) + gpus <= cap:
        if quiet or now >= QUIET[1]:
            return "ascend:preemptible-nextgen", []
        if QUIET[0] - now >= timedelta(minutes=45):      # cut off at the quiet window, or dropped if still waiting
            return "ascend:preemptible-nextgen", [f"--deadline={QUIET[0]:%Y-%m-%dT%H:%M:%S}", "--time-min=0:30:00"]
    if used.get("ascend:nextgen", 0) + gpus <= NEXTGEN_CAP:
        return "ascend:nextgen", []
    return None


def eastern(text: str) -> datetime:
    """A time without a zone, Eastern as the login node: one with a zone could not be compared with datetime.now()."""
    when = datetime.fromisoformat(text)
    if when.tzinfo is not None:
        raise argparse.ArgumentTypeError(f"{text}: give the time without a zone (Eastern)")
    return when


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", default="A", help="comma-separated: A, B or A,B")
    parser.add_argument("--models", default=None,
                        help="comma-separated, in the order of their turns; all of configs/olmo_evals.json if left out")
    parser.add_argument("--stop", type=eastern, default=STOP,
                        help="when the driver stops submitting, Eastern, e.g. 2026-12-18T18:00 (default STOP)")
    return parser.parse_args(argv)


def main() -> None:
    lock = (ROOT / "logs" / "drive-olmo-evals.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        say("another driver runs; this one stops")
        sys.exit("another driver runs: stop it first, then start one with every group (--groups A,B)")
    args = arguments()
    plan = json.loads((ROOT / "code" / "configs" / "olmo_evals.json").read_text())
    if args.models:
        plan["models"] = {name: plan["models"][name] for name in args.models.split(",")}
    work = units(plan, args.groups.split(","))
    given_up: set[str] = set()
    say(f"driver started: groups {args.groups}, {len(work)} units, stops at {args.stop:%m-%d %H:%M}")
    env = {key: value for key, value in os.environ.items() if not key.startswith("OLMOEV_")}      # no test settings
    while True:
        if datetime.now() >= args.stop:
            say(f"--stop ({args.stop:%m-%d %H:%M}) has passed; the driver stops")
            return
        try:
            jobs, others = my_jobs()
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            say(f"squeue failed ({error}); trying again in two minutes")
            time.sleep(120)
            continue
        used: dict[str, int] = {}
        for partition, _, gpus in jobs.values():
            used[partition] = used.get(partition, 0) + gpus
        left, full = 0, set()      # full: clusters where every cap is full or sbatch refused, until the next round
        for unit in work:
            if (unit["out"] / "DONE").exists() or unit["job"] in given_up:
                continue
            left += 1
            length = RESOURCES[unit["model"]][2]
            places = [place for place in placements(unit["model"], unit["group"], unit["label"])
                      if place[0] not in full]
            if not places or unit["job"] in jobs or not ready_for_eval(unit):
                continue
            if failures(unit) >= FAILS:
                given_up.add(unit["job"])
                say(f"{unit['job']}: {FAILS} failed jobs in a row; left alone")
                continue
            for cluster, gpus, hour in places:
                chosen = partition_for(cluster, gpus, used, datetime.now(), hour,
                                       shared="ascend:preemptible-nextgen" in others,
                                       final=unit["label"] == "final")
                if chosen is not None:
                    break
                full.add(cluster)      # the units after this one on that placement wait too, so the order holds
            if chosen is None:
                continue
            where, extra = chosen
            partition = where.split(":")[1]
            command = ["sbatch", "--parsable", f"--clusters={where.split(':')[0]}", f"--partition={partition}",
                       f"--gpus-per-node={gpus}", f"--cpus-per-task={CPUS[unit['group']] * gpus}",
                       f"--time={hour}:00:00", f"--nice={nice(unit['label'])}", f"--job-name={unit['job']}",
                       *extra, "scripts/run_olmo_evals_osc.sh", unit["repo"], unit["revision"], str(unit["out"]),
                       str(length), *tasks(unit)]
            try:
                done = subprocess.run(command, cwd=ROOT / "code", capture_output=True, text=True,
                                      env=job_env(env, unit["model"], unit["group"]), timeout=120)
            except subprocess.SubprocessError as error:
                say(f"{unit['job']}: sbatch failed: {error}")
                full.add(cluster)
                continue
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
