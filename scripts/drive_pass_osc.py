"""Keep the runs of a pass plan going on OSC without an open session (Python 3 of the login node, no torch).

The plan (JSON) has "downloads": streams, each an ordered list of list files for download_revisions_osc.sh,
and "runs": chains for run_checkpoint_pass_osc.sh, in order of priority. Every two minutes:
  - a stream without a queued or running job gets a job for its first list file that is not finished: some
    revision of it has no "<repo>@<revision> ok" line in any download log. Before the job starts, the revisions
    already fetched go to <list>.fetched, so that the job skips them even when they have left the cache. A list
    whose name starts with "dl_pythia" waits while the Pythia checkpoints in the cache exceed --pythia-cap GB.
    After an HTTP 429/503 the stream rests 45 minutes; after three jobs of one list in a row that fetched
    nothing it stops. A revision counts as fetched once any list's log names it, so a list that fetches the
    same revisions again in another way (dl_pythia_2.8b_v3.txt) has to be submitted by hand;
  - a run that is not complete and has no job gets one, once its first and last points and the next point it
    needs are in the cache, at most --max jobs per run. The driver counts records by step only: after a chain
    changes, run its pass once by hand with --redo (its jobs stop at once on records of the old chain, and a
    run whose old records cover every step counts as complete here).
It stops when every run is complete. Its log: <root>/logs/drive-pass.log.

  nohup python3 scripts/drive_pass_osc.py configs/pass_plan.json >/dev/null 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/fs/ess/PAS2324/zhu.3944/postdyn_svd")
HUB = Path("/fs/scratch/PAS2324/zhu.3944/hf/hub")
LOG = ROOT / "logs" / "drive-pass.log"


def say(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(time.strftime("%m-%d %H:%M:%S ") + message + "\n")


def snapshot(repo: str, revision: str) -> Path | None:
    cache = HUB / f"models--{repo.replace('/', '--')}"
    ref = cache / "refs" / revision
    return cache / "snapshots" / ref.read_text().strip() if ref.is_file() else None


def ready(point: dict) -> bool:
    """The rule of run_checkpoint_pass.ready, without torch: complete safetensors, or a complete pickle."""
    if "path" in point:
        return Path(point["path"]).is_dir()
    folder = snapshot(point["repo"], point["revision"])
    if folder is None or not folder.is_dir():
        return False
    for index_name, single in (("model.safetensors.index.json", "model.safetensors"),
                               ("pytorch_model.bin.index.json", "pytorch_model.bin")):
        index = folder / index_name
        names = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {single}
        if all((folder / name).exists() for name in names):
            return True
    return False


def done_steps(out: Path, name: str) -> set[int]:
    # not postdyn.persistence.read_jsonl: that module imports torch, which the login node's Python does not have
    path = out / name
    if not path.is_file():
        return set()
    steps = set()
    for line in path.read_text().splitlines():
        try:
            steps.add(json.loads(line)["step"])
        except (ValueError, KeyError):
            pass
    return steps


def progress(run: dict) -> tuple[int, int | None, list[dict]]:
    """(complete points of the run's block, index of the first incomplete one in the chain, the chain's points)."""
    points = next(c for c in json.loads((ROOT / "code" / run["config"]).read_text())["chains"]
                  if c["name"] == run["chain"])["points"]
    part, parts = run.get("part", (0, 1))
    lo, hi = part * len(points) // parts, (part + 1) * len(points) // parts
    out = ROOT / "results" / run["run"]
    only = run.get("only", "svd,shares,weights,loss").split(",")
    files = {"svd": "steps.jsonl", "weights": "weights.jsonl", "shares": "shares.jsonl", "loss": "loss.jsonl"}
    if not any(a.startswith("--loss-data") for a in run.get("args", [])):
        only = [part for part in only if part != "loss"]
    parts = [done_steps(out, files[part]) | ({points[0]["step"]} if part == "shares" else set()) for part in only]
    complete = [all(p["step"] in done for done in parts) for p in points[lo:hi]]
    first = next((lo + i for i, c in enumerate(complete) if not c), None)
    return sum(complete), first, points


def queued(cluster: str, name: str) -> bool:
    """A job of this name is queued or running; an squeue error counts as queued."""
    try:
        out = subprocess.run(["squeue", "-h", "-M", cluster, "-u", os.environ["USER"], "-n", name, "-o", "%i"],
                             capture_output=True, text=True, timeout=60, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return True
    return any(line.strip().isdigit() for line in out.splitlines())


def sbatch(cluster: str, options: list[str], script: str, args: list[str]) -> str:
    result = subprocess.run(["sbatch", "--parsable", "-M", cluster, *options, script, *args],
                            capture_output=True, text=True, cwd=ROOT / "code", timeout=120)
    return (result.stdout.strip() or result.stderr.strip()).split(";")[0]


def failed_in_a_row(tries: dict[str, int], seen: dict[str, int], listing: str, done: int) -> int:
    """Jobs of a list in a row that fetched nothing: `done` (revisions fetched now) has not grown since the last
    job of the list was submitted."""
    tries[listing] = tries.get(listing, 0) + 1 if seen.get(listing) == done else 0
    seen[listing] = done
    return tries[listing]


def fetched_revisions() -> set[str]:
    """'<repo> <revision>' of every revision a download job reported as fetched."""
    found: set[str] = set()
    for log in (ROOT / "logs").glob("dl-*.out"):
        for match in re.finditer(r"^(\S+)@(\S+) ok \(", log.read_text(errors="replace"), re.M):
            found.add(f"{match.group(1)} {match.group(2)}")
    return found


def listed(listing: str) -> list[str]:
    lines = (ROOT / "code" / listing).read_text().splitlines()
    return [" ".join(line.split()[:2]) for line in lines if line.strip() and not line.startswith("#")]


def cache_gb(prefix: str) -> float:
    total = 0
    for repo in HUB.glob(f"models--{prefix}*"):
        for root, _, files in os.walk(repo / "blobs"):
            total += sum(os.lstat(os.path.join(root, f)).st_size for f in files)
        for converted in repo.glob("snapshots/*/model.safetensors"):
            if not converted.is_symlink():
                total += converted.stat().st_size
    return total / 1e9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan")
    parser.add_argument("--max", type=int, default=15, help="jobs per run at most")
    parser.add_argument("--pythia-cap", type=float, default=4000, help="GB of Pythia checkpoints before new lists wait")
    args = parser.parse_args()
    plan = json.loads((ROOT / "code" / args.plan).read_text())
    runs = []
    for run in plan["runs"]:      # "parts": n splits a chain over n jobs, each with its own output folder
        n = run.get("parts", 1)
        for i in range(n):
            block = run if n == 1 else {**run, "run": f"{run['run']}-p{i}", "part": (i, n),
                                        "args": [*run.get("args", []), "--part", f"{i}/{n}"]}
            block = {**block, "job": block["run"]}
            if "loss_on" not in run:
                runs.append(block)
                continue
            # "loss_on": the loss of each point in a job of its own, on a GPU with more memory
            runs.append({**block, "only": "svd,shares,weights", "args": [*block["args"], "--only", "svd,shares,weights"]})
            loss = {k: v for k, v in run["loss_on"].items() if k != "args"}      # its own "args" come last and win
            runs.append({**block, **loss, "job": block["run"] + "-loss", "only": "loss",
                         "args": [*block["args"], "--only", "loss", *run["loss_on"].get("args", [])]})
    submitted: dict[str, int] = {}
    tries: dict[str, int] = {}      # download jobs per list in a row that fetched nothing
    seen: dict[str, int] = {}       # revisions of a list fetched when its last job was submitted
    stopped: set[str] = set()
    say(f"driver started with {args.plan}")
    while True:
        # downloads
        fetched = fetched_revisions()
        for stream in plan["downloads"]:
            name = f"dl-{stream['name']}"
            if stream["name"] in stopped or queued("cardinal", name):
                continue
            for listing in stream["lists"]:
                wanted = listed(listing)
                if all(line in fetched for line in wanted):
                    continue
                stem = Path(listing).stem
                logs = sorted((ROOT / "logs").glob(f"dl-{stem}-*.out"), key=lambda f: f.stat().st_mtime)
                last = logs[-1].read_text(errors="replace")[-2000:] if logs else ""
                if re.search(r"HTTP (429|503)", last) and time.time() - logs[-1].stat().st_mtime < 45 * 60:
                    break
                if stem.startswith("dl_pythia") and cache_gb("EleutherAI--pythia") > args.pythia_cap:
                    break
                if failed_in_a_row(tries, seen, listing, sum(line in fetched for line in wanted)) >= 3:
                    stopped.add(stream["name"])
                    say(f"{name}: three jobs of {listing} fetched nothing; the stream stops")
                    break
                (ROOT / "code" / (listing + ".fetched")).write_text("".join(f"{line}\n" for line in wanted if line in fetched))
                job = sbatch("cardinal", ["--partition=cpu", "--time=12:00:00", f"--job-name={name}",
                                          f"--output={ROOT}/logs/dl-{stem}-%j.out", f"--error={ROOT}/logs/dl-{stem}-%j.err"],
                             "scripts/download_revisions_osc.sh", [listing])
                say(f"{name}: {listing} ({sum(line in fetched for line in wanted)}/{len(wanted)} fetched) -> job {job}")
                break
        # runs
        open_runs = 0
        for run in runs:
            count, first, points = progress(run)
            if first is None:
                continue
            open_runs += 1
            name = f"pass-{run['job']}"
            if submitted.get(name, 0) >= args.max or queued(run["cluster"], name):
                continue
            needed = [points[0], points[-1], *points[max(first - 2, 0):first + 1]]
            if not all(ready(p) for p in needed):
                continue
            # short jobs on several partitions at once (a list such as debug-nextgen,nextgen): with a low
            # fair share, only the debug slots and the gaps the backfill scheduler finds come in time
            hours = run.get("hours", 1.0)
            options = [f"--partition={run['partition']}", f"--time={int(hours)}:{int(hours % 1 * 60):02d}:00",
                       f"--mem={run['mem']}", f"--job-name={name}", f"--nice={run.get('nice', 0)}"]
            job = sbatch(run["cluster"], options, "scripts/run_checkpoint_pass_osc.sh",
                         [run["config"], run["chain"], run["run"], "--wait", "300",
                          "--hours", str(run.get("stop", hours - 0.3)),
                          "--delete", *run.get("args", [])])
            submitted[name] = submitted.get(name, 0) + 1
            say(f"{name}: {count} done, job {job} (round {submitted[name]})")
        if open_runs == 0:
            say("all runs complete")
            return
        (ROOT / "logs" / "drive-pass.alive").touch()      # a heartbeat for whoever watches the driver
        time.sleep(120)


if __name__ == "__main__":
    main()
