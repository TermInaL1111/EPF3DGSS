#!/usr/bin/env bash
# Run after the corresponding train, base224 and base504 phases have finished.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm=${1:?short or visibility}
work=/data/userwj/epf-runs/nvs_504_1207
case "$arm" in short) gpu=0;; visibility) gpu=1;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES=$gpu
unit="epf-1207-504-$arm-full.service"
while systemctl --user is-active --quiet "$unit"; do sleep 180; done
python scripts/audit_nvs_504.py validation --arm "$arm" > "$work/$arm.validation.tmp"
mv "$work/$arm.validation.tmp" "$work/$arm.validation.json"
# Fixed 12k endpoint. Do not choose checkpoints using the published queries.
if [[ $arm == short ]]; then
    bash scripts/run_nvs_504.sh short test224 "$gpu"
    bash scripts/run_nvs_504.sh short test "$gpu"
else
    bash scripts/eval_nvs_504_pairs.sh "$gpu"
fi
