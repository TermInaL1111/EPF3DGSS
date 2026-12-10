#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm=$1
gpu=$2
run=/data/userwj/epf-runs
work="$run/ray_research_504_1209"
deps=/data/userwj/projects/epf-deps
step=012000
case "$arm:$gpu" in
    spatial_control:0) head=ray_joint_feedback_spatial ;;
    feedback:1) head=ray_joint_feedback ;;
    control:0|color_edge:1) work="$run/ray_front_color_1210"; step=020000; head=ray_joint_feedback_spatial ;;
    *) exit 2 ;;
esac
weights="$work/${arm}_train/step_$step.pt"
replay="$work/edge_validation/$arm"
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
exec 9>"$run/epf-gpu$gpu.lock"
flock 9
[[ -s "$weights" && -s "$work/${arm}_train/wide.json" ]]
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$run/eventscape_realm_20k/geometry/latest.pt" "$replay" \
    --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
    --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --known-source-intrinsics \
    --head "$head" --init-head "$weights" --target-offset 4 --image-size 504 --seed 11 --lpips \
    --lr 0.0001 --validation-only --report-source-depth --steps 0 --val-limit 144 --save-query-rasters
python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
    "$deps/fast-feature-fields" "$weights" "$replay/wide.json" --assets "$EPF_ASSETS" \
    --report-source-geometry --report-coverage --preview "$replay/wide.png" --sequences zurich_city_01_{a,b,c,d,e,f} \
    --save-query-rasters "$replay/rasters_wide"
