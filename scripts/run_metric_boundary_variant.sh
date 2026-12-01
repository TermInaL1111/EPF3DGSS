#!/usr/bin/env bash
# Two independent research variants, each with a dedicated slot on GPU 1.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:?Choose weak-metric or tiled}" in
    weak-metric)
        export EPF_METRIC_BOUNDARY_DIR=eventscape_metric_boundary_weak
        export EPF_METRIC_GPU_LOCK=epf-gpu1-boundary-weak.lock
        export EPF_METRIC_WEIGHT=.05 EPF_METRIC_TILE_WEIGHT=0
        ;;
    tiled)
        export EPF_METRIC_BOUNDARY_DIR=eventscape_metric_boundary_tiled
        export EPF_METRIC_GPU_LOCK=epf-gpu1-boundary-tiled.lock
        export EPF_METRIC_WEIGHT=.05 EPF_METRIC_TILE_WEIGHT=.20
        ;;
    *) exit 2 ;;
esac
free="$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits)"
if (( free < 16000 )); then
    echo "GPU 1 has only $free MiB free" >&2
    exit 1
fi
bash scripts/run_metric_boundary_ablation.sh full
run="/data/userwj/epf-runs/$EPF_METRIC_BOUNDARY_DIR"
backup="/data/userwj/epf-runs/weight_backups/2026-12-02_depth_sweep/$1"
mkdir -p "$backup"
cp --reflink=auto "$run/training/config.json" "$run"/training/step_*.pt "$backup/"
(cd "$backup" && sha256sum config.json step_*.pt > SHA256SUMS && sha256sum -c SHA256SUMS)
bash scripts/run_metric_boundary_nvs.sh full
