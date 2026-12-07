#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
work="$run/nvs_504_1207"
deps=/data/userwj/projects/epf-deps
width=${1:?224 or 504}
case "$width" in 224) gpu=0;; 504) gpu=1;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES=$gpu
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
exec 9>"$run/epf-gpu$gpu.lock"
flock 9
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$run/eventscape_realm_20k/geometry/latest.pt" "$work/appearance_audit/$width" \
    --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
    --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --head octree_pixel \
    --target-offset 4 --seed 11 --lpips --image-size "$width" --reference-sources --target-pixel-centers \
    --steps 0 --validation-only --val-limit 144 --report-source-depth --appearance-control --photometric-oracle \
    --init-head "$work/rgb_objective/${width}_train/step_012000.pt"
