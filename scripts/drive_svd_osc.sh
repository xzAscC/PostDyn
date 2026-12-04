#!/usr/bin/env bash
# Keep the runs of a plan file going on Ascend without an open session. Every two minutes, for each run:
# once all its checkpoints are in the cache, submit the jobs of the stage that is due (the decompositions of
# run_svd_dynamics_osc.sh in blocks, then the feature activations of run_svd_features_osc.sh in shards) unless
# jobs of that stage are queued. What a preempted or timed-out job left is submitted again, at most MAX rounds
# per stage. It stops when every run is complete or given up; its log is logs/driver.log.
# Plan line: <run> <checkpoints> <svd blocks> <feature shards, 0: none> <time> <mem> <source> [run_svd_dynamics.py args]
#   source: MODEL=<repo> (step<N> revisions in the cache) or CHAIN=<chains file>:<chain name> (points with a repo)
# Usage (on an Ascend login node): nohup scripts/drive_svd_osc.sh configs/svd_plan_osc.txt >/dev/null 2>&1 &
set -u
PLAN=$1
ROOT=/fs/ess/PAS2324/zhu.3944/postdyn_svd
HUB=/fs/scratch/PAS2324/zhu.3944/hf/hub
MAX=${MAX:-6}
declare -A ROUNDS GIVEN_UP
cd "$ROOT/code" || exit 1

say() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$ROOT/logs/driver.log"; }

cached() {      # step checkpoints of repo $1 whose weights are complete in the cache
    local cache=$HUB/models--${1//\//--} n=0 ref
    for ref in "$cache"/refs/step*; do
        [ -e "$cache/snapshots/$(cat "$ref" 2>/dev/null)/model.safetensors" ] && n=$((n + 1))
    done
    echo "$n"
}

chain_ready() { # every point of chain $1 (<chains file>:<name>) is complete in the cache: the rule of folder_of
    python3 - "$HUB" "${1%%:*}" "${1##*:}" << 'PY'
import json, sys
from pathlib import Path

hub, config, name = sys.argv[1:]
for point in next(c for c in json.loads(Path(config).read_text())["chains"] if c["name"] == name)["points"]:
    cache = Path(hub) / ("models--" + point["repo"].replace("/", "--"))
    ref = cache / "refs" / point["revision"]
    folder = cache / "snapshots" / ref.read_text().strip() if ref.is_file() else None
    index = folder / "model.safetensors.index.json" if folder else None
    names = set(json.loads(index.read_text())["weight_map"].values()) if index and index.is_file() else {"model.safetensors"}
    if folder is None or not all((folder / n).exists() for n in names):
        sys.exit(1)
PY
}

idle() {        # no job of this name is queued or running; an squeue error counts as busy
    local jobs
    jobs=$(squeue -h -u "$USER" -n "$1" -o %i) || return 1
    [ -z "$jobs" ]
}

submit() {      # submit <job name> <script> <shards> <time> <mem> <source> <run> [args]: one job per shard
    local name=$1 script=$2 shards=$3 time=$4 mem=$5 source=$6 run=$7 i id
    shift 7
    ROUNDS[$name]=$((${ROUNDS[$name]:-0} + 1))
    for i in $(seq 0 $((shards - 1))); do
        # shellcheck disable=SC2068  # the extra arguments are separate words
        id=$(env "${source/:/ }" RUN="$run" sbatch --parsable --job-name="$name" --time="$time" --mem="$mem" \
            "$script" --shard "$i/$shards" $@)
        say "$name $i/$shards: job $id (round ${ROUNDS[$name]})"
    done
}

say "driver started with $PLAN"
while true; do
    open=0
    while read -r run count blocks shards time mem source extra <&3; do      # fd 3: sbatch must not read the plan
        case $run in '' | '#'*) continue ;; esac
        svd=0
        [ -f "$ROOT/results/$run/steps.jsonl" ] && svd=$(wc -l < "$ROOT/results/$run/steps.jsonl")
        feat=$(find "$ROOT/results/$run-features/steps" -name 'step*.safetensors' 2>/dev/null | wc -l)
        stage=svd-$run
        script=scripts/run_svd_dynamics_osc.sh
        if [ "$svd" -ge "$count" ]; then
            { [ "$shards" -eq 0 ] || [ "$feat" -ge "$count" ]; } && continue      # the run is complete
            stage=feat-$run
            script=scripts/run_svd_features_osc.sh
            blocks=$shards
            extra=
        fi
        if [ "${ROUNDS[$stage]:-0}" -ge "$MAX" ]; then
            [ -z "${GIVEN_UP[$stage]:-}" ] && say "$stage: no more submissions after $MAX rounds"
            GIVEN_UP[$stage]=1
            idle "$stage" || open=1      # its last jobs may still complete the stage: wait for them
            continue
        fi
        open=1
        case $source in
            MODEL=*) [ "$(cached "${source#MODEL=}")" -ge "$count" ] || continue ;;
            CHAIN=*) chain_ready "${source#CHAIN=}" || continue ;;
        esac
        # shellcheck disable=SC2086
        idle "$stage" && submit "$stage" "$script" "$blocks" "$time" "$mem" "$source" "$run" $extra
    done 3< "$PLAN"
    [ "$open" -eq 0 ] && break
    sleep 120
done
say "driver done"
