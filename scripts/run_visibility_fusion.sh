#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh

case "$1" in
    average) head=octree_pixel ;;
    visibility) head=octree_pixel_visibility_only ;;
    event_support) head=octree_pixel_visibility ;;
    *) exit 2 ;;
esac
case "$2" in
    0|1) export CUDA_VISIBLE_DEVICES="$2" ;;
    *) exit 2 ;;
esac

deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
run=/data/userwj/epf-runs
experiment="$run/visibility_fusion"
steps=12000
initial="$run/octree_pixel_mixed_12k/latest.pt"
out="$experiment/$1"
case "${3:-train}" in
    train) mode=(--steps "$steps" --validation-only --save-every 4000) ;;
    test)
        initial="$out/step_012000.pt"
        out="$experiment/test_$1"
        mode=(--steps 0 --appearance-control)
        ;;
    *) exit 2 ;;
esac

python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$run/eventscape_realm_20k/geometry/latest.pt" "$out" \
    --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "$run/eventscape_rgbd_cameras" \
    --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
    --head "$head" --geometry predicted --known-source-intrinsics --target-offset 4 \
    --init-head "$initial" --lr 1e-4 --lpips --seed 11 --val-limit 144 "${mode[@]}"

if [[ "${3:-train}" == test ]]; then
    flight="$EPF_MVSEC/indoor_flying"
    python -u dvlt_real_transfer.py "$flight" "$flight/calibration/camchain-imucam-indoor_flying.yaml" \
        "$EPF_ASSETS" "$initial" "$deps/fast-feature-fields" "$EPF_ASSETS/f3.pth" \
        "$out/mvsec.json" --known-source-intrinsics --calibrated-source-control --input-path-control --appearance-control --lpips
    python -u dvlt_real_transfer.py "$flight" "$flight/calibration/camchain-imucam-indoor_flying.yaml" \
        "$EPF_ASSETS" "$initial" "$deps/fast-feature-fields" "$EPF_ASSETS/f3.pth" \
        "$out/mvsec_preview.json" --known-source-intrinsics --calibrated-source-control \
        --appearance-control --preview-dir "$out/mvsec_preview"
fi
