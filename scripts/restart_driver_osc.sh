#!/usr/bin/env bash
# Restart drive_pass_osc.py: stop the running one, cancel the pending pass jobs it submitted, start it again.
cd /fs/ess/PAS2324/zhu.3944/postdyn_svd/code
pkill -u "$USER" -f '^python3 scripts/drive_pass_osc.py'
for c in ascend cardinal pitzer; do ids=$(squeue -M $c -u "$USER" -h -t PD -o "%i %j" | awk '$2 ~ /^pass-/ {print $1}'); [ -n "$ids" ] && scancel -M $c $ids; done
nohup python3 scripts/drive_pass_osc.py configs/pass_plan.json --max 60 >> ../logs/drive-pass.nohup 2>&1 < /dev/null &
disown
echo "driver $!"
