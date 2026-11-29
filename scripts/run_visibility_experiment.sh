#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

run=/data/userwj/epf-runs/visibility_fusion
mkdir -p "$run"
exec 9>"$run/experiment.lock"
flock -n 9

(
    bash scripts/run_visibility_fusion.sh average 0
    bash scripts/run_visibility_fusion.sh event_support 0
) >> "$run/gpu0.log" 2>&1 &
gpu0=$!
bash scripts/run_visibility_fusion.sh visibility 1 >> "$run/gpu1.log" 2>&1 &
gpu1=$!
status0=0
status1=0
wait "$gpu0" || status0=$?
wait "$gpu1" || status1=$?
((status0 == 0 && status1 == 0))

if [[ ! -s "$run/selection.json" ]]; then
    python3 scripts/summarize_visibility_fusion.py "$run" "$run/selection.json"
fi
selected="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$run/selection.json")"
printf 'Validation selection locked: %s\n' "$selected"
bash scripts/run_visibility_fusion.sh average 0 test >> "$run/test_average.log" 2>&1 &
gpu0=$!
bash scripts/run_visibility_fusion.sh "$selected" 1 test >> "$run/test_selected.log" 2>&1 &
gpu1=$!
wait "$gpu0" || status0=$?
wait "$gpu1" || status1=$?
((status0 == 0 && status1 == 0))

if [[ ! -s "$run/comparison.json" ]]; then
    python3 scripts/summarize_visibility_fusion.py "$run" "$run/comparison.json" --selection "$run/selection.json"
fi
printf 'Held-out comparison written.\n'
