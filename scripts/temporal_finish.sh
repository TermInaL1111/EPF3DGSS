#!/bin/bash
# Only read validated final checkpoints. Never starts or restarts a training job.
set -euo pipefail
cd "$(dirname "$0")/.."
base=/data/userwj/epf-runs/tartanair_1215/temporal_1220/formal
for arm in pooled ordered; do
    until [[ -s "$base/$arm/future_020000.json" && -s "$base/$arm/native_020000.json" && -s "$base/$arm/step_020000.pt" ]]; do
        sleep 60
    done
done
source scripts/server_env.sh
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH" PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES='' python -Bu scripts/temporal_audit.py
for gpu in 0 1; do
    (
        bash scripts/temporal_run.sh "$gpu" eval
        bash scripts/temporal_run.sh "$gpu" ablate
    ) &
    jobs_by_gpu[$gpu]=$!
done
status=0
for pid in "${jobs_by_gpu[@]}"; do wait "$pid" || status=1; done
exit "$status"
