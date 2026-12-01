#!/usr/bin/env bash
# Geometry-transfer probe with an identical frozen 12k scene head and camera gauge.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=1
deps=/data/userwj/projects/epf-deps
run=/data/userwj/epf-runs
out="$run/matched_depth_teacher"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
test -s "$out/comparison.json"
python scripts/compare_matched_teacher_renders.py prepare "$out" "$run/visibility_fusion/visibility/step_012000.pt"
exec 9>"$run/epf-gpu1.lock"
flock 9
flight="$EPF_MVSEC/indoor_flying"
for arm in depth_supervised depth_with_rgb_teacher; do
    path="$out/$arm"
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "$path/latest.pt" "$path/render" --eventscape-root /data/userwj/datasets/EventScape \
        --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
        --head octree_pixel_visibility_only --geometry predicted --known-source-intrinsics \
        --target-offset 4 --steps 0 --init-head "$path/frozen_scene.pt" --lpips --seed 11
    python -u dvlt_real_transfer.py "$flight" "$flight/calibration/camchain-imucam-indoor_flying.yaml" \
        "$EPF_ASSETS" "$path/frozen_scene.pt" "$deps/fast-feature-fields" "$EPF_ASSETS/f3.pth" \
        "$path/mvsec.json" --known-source-intrinsics --lpips
done
python scripts/compare_matched_teacher_renders.py summarize "$out" results/visibility_fusion/test_visibility
