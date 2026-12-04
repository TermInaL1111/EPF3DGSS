#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
device="${1:?Specify physical GPU 0 or 1}"
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac
stage="${2:?Specify smoke or validation}"
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
depth="$run/weight_backups/2026-12-03_depth_gauge"
out="${3:-$run/event_motion_depth_20261204}"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
export OPENBLAS_NUM_THREADS=1
lock="$run/epf-gpu$device.lock"
options=()
case "$stage" in
    smoke)
        available=$(nvidia-smi --id="$device" --query-gpu=memory.free --format=csv,noheader,nounits)
        (( available >= 32000 ))
        lock="$run/epf-gpu$device-event-motion-smoke.lock"
        options=(--limit 1)
        ;;
    validation) ;;
    *) exit 2 ;;
esac
exec 9>"$lock"
flock 9
mkdir -p "$out"
python -u scripts/audit_event_motion_depth.py results/warm_geometry_interpolation/original/val_000000.json \
    "$run/dsec_temporal_cameras/val.json" "$run/eventscape_rgbd_cameras/val.json" \
    "$EPF_DSEC" /data/userwj/datasets/EventScape/Town05_val.zip "$out/predicted_${stage}.json" \
    --assets "$EPF_ASSETS" --original "$base/octree_visibility_12k.pt" \
    --shape "$depth/shape/step_012000.pt" --scale "$depth/scale/step_012000.pt" \
    --scale-render "$run/weight_backups/2026-12-04_scale_render/scale/step_012000.pt" "${options[@]}"
