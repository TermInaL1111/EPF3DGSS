#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh

case "$1" in
    control) losses=() ;;
    mse) losses=(--mse-weight 1) ;;
    mse_gradient) losses=(--mse-weight 1 --gradient-weight 0.2) ;;
    *) exit 2 ;;
esac
case "$2" in
    0|1) export CUDA_VISIBLE_DEVICES="$2" ;;
    *) exit 2 ;;
esac

deps=/data/userwj/projects/epf-deps
run=/data/userwj/epf-runs
experiment="$run/photometric_sweep"
backups="$run/weight_backups/2026-12-02_photometric_sweep"
initial="$backups/octree_visibility_12k.pt"
geometry="$backups/event_dvlt_realm_20k.pt"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"

out="$experiment/$1"
case "$3" in
    smoke)
        out="$experiment/smoke_$1"
        mode=(--steps 1 --validation-only --val-limit 2 "${losses[@]}")
        ;;
    train)
        mode=(--steps 2000 --validation-only --save-every 1000 --val-limit 144 "${losses[@]}")
        ;;
    test)
        initial="$backups/$1/step_002000.pt"
        out="$experiment/test_$1"
        mode=(--steps 0 --appearance-control)
        ;;
    *) exit 2 ;;
esac

python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$geometry" "$out" \
    --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "$run/eventscape_rgbd_cameras" \
    --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
    --head octree_pixel_visibility_only --geometry predicted --known-source-intrinsics --target-offset 4 \
    --init-head "$initial" --lr 1e-4 --lpips --seed 11 "${mode[@]}"

if [[ "$3" == test ]]; then
    flight="$EPF_MVSEC/indoor_flying"
    python -u dvlt_real_transfer.py "$flight" "$flight/calibration/camchain-imucam-indoor_flying.yaml" \
        "$EPF_ASSETS" "$initial" "$deps/fast-feature-fields" "$EPF_ASSETS/f3.pth" \
        "$out/mvsec.json" --known-source-intrinsics --calibrated-source-control --input-path-control \
        --appearance-control --lpips
    python -u dvlt_real_transfer.py "$flight" "$flight/calibration/camchain-imucam-indoor_flying.yaml" \
        "$EPF_ASSETS" "$initial" "$deps/fast-feature-fields" "$EPF_ASSETS/f3.pth" \
        "$out/mvsec_preview.json" --known-source-intrinsics --calibrated-source-control \
        --appearance-control --preview-dir "$out/mvsec_preview"
fi
