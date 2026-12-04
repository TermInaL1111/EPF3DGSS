#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
step="${1:?Specify 4000, 8000 or 12000}"
case "$step" in 4000|8000|12000) ;; *) exit 2 ;; esac
work="${2:-/data/userwj/epf-runs/source_raster_color_20261204}"
export PYTHONPATH="$PWD:$PYTHONPATH"
folder="$work/details_$step"
printf -v snapshot 'step_%06d.pt' "$step"
for arm in query aligned; do
    test -s "$work/${arm}_train/$snapshot"
done
for arm in original query aligned; do
    gpu=0
    [[ "$arm" != aligned ]] || gpu=1
    if [[ ! -s "$folder/$arm/evaluation/val_000000.json" ]]; then
        bash scripts/evaluate_source_raster_details.sh "$arm" "$step" "$gpu" "$work"
    fi
done
if [[ ! -s "$folder/audit.json" ]]; then
    python scripts/summarize_source_raster_details.py "$step" "$work" results "$folder/audit.json"
fi
if [[ ! -s "$folder/transfer.json" ]]; then
    python scripts/compare_source_raster_transfer.py "$folder/audit.json" results/academic_1203/validation_event_support.json \
        "$folder/original/evaluation/val_000000.json" "$folder/query/evaluation/val_000000.json" \
        "$folder/aligned/evaluation/val_000000.json" "$folder/transfer.json"
fi
