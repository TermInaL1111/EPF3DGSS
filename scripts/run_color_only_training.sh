#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh

deps=/data/userwj/projects/epf-deps
run=/data/userwj/epf-runs
backup="$run/weight_backups/2026-12-02_photometric_sweep"
initial="$backup/octree_visibility_12k.pt"
geometry="$backup/event_dvlt_realm_20k.pt"
export CUDA_VISIBLE_DEVICES=1
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"

case "${1:?Choose control or source}" in
    control) arm=control; loss=() ;;
    source) arm=source; loss=(--leaf-color-weight .5) ;;
    *) exit 2 ;;
esac
out="$run/color_only_training/$arm"
case "${2:-train}" in
    smoke)
        args=(--steps 2 --validation-only --val-limit 2 --color-head-only "${loss[@]}")
        out="$run/color_only_training/smoke_$arm"
        ;;
    train)
        args=(--steps 2000 --validation-only --val-limit 144 --save-every 1000 --color-head-only "${loss[@]}")
        ;;
    test)
        initial="$run/color_only_training/$arm/step_002000.pt"
        args=(--steps 0 --appearance-control)
        out="$run/color_only_training/test_$arm"
        ;;
    *) exit 2 ;;
esac
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$out" \
    --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
    --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --known-source-intrinsics \
    --target-offset 4 --head octree_pixel_visibility_only --init-head "$initial" --seed 11 --lpips \
    --lr 1e-4 "${args[@]}"
if [[ "${2:-train}" == test ]]; then
    flight="$EPF_MVSEC/indoor_flying"
    python -u dvlt_real_transfer.py "$flight" "$flight/calibration/camchain-imucam-indoor_flying.yaml" \
        "$EPF_ASSETS" "$initial" "$deps/fast-feature-fields" "$EPF_ASSETS/f3.pth" \
        "$out/mvsec.json" --known-source-intrinsics --calibrated-source-control --input-path-control \
        --appearance-control --lpips
    for scene in office0 office2 office3 room0 room2; do
        python -u evaluate_replica_epf.py "/data/userwj/datasets/event_replica/$scene" \
            "$deps/IncEventGS/configs/SimuEvent/replica_$scene.yaml" "$EPF_ASSETS" "$initial" \
            "$out/replica/$scene"
    done
fi
