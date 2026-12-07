#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=0,1
work=/data/userwj/epf-runs/nvs_504_1207
units=(epf-1207-scratch-224-parallel.service epf-1207-scratch-504-parallel.service)
while systemctl --user is-active --quiet "${units[@]}"; do
    sleep 180
done
python scripts/audit_nvs_504.py scratch > "$work/scratch.validation.tmp"
mv "$work/scratch.validation.tmp" "$work/scratch.validation.json"
# Report the preregistered endpoint on the same holdout windows for both resolutions.
# These two diagnostics do not determine checkpoint selection.
bash scripts/run_nvs_504.sh visibility scratch224 0 &
first=$!
bash scripts/run_nvs_504.sh visibility scratch504 1 &
second=$!
wait "$first"
wait "$second"
python scripts/audit_nvs_504.py scratch-holdout > "$work/scratch.holdout.tmp"
mv "$work/scratch.holdout.tmp" "$work/scratch.holdout.json"
