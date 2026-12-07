#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
device=${1:?physical GPU 0 or 1}
case "$device" in 0|1) ;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="$device"
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/nvs_pixel_attributes_1207"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
exec 9>"$run/epf-gpu$device.lock"
flock 9
for arm in control pixel; do
    weight="$work/${arm}_train/step_012000.pt"
    head=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["head"])' "$work/${arm}_train/config.json")
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "$run/eventscape_realm_20k/geometry/latest.pt" "$work/attribute_validation/$arm" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --head "$head" --geometry predicted \
        --known-source-intrinsics --target-offset 4 --image-size 504 --seed 11 --lpips --lr 1e-4 \
        --init-head "$weight" --report-source-depth --steps 0 --render-attribute-controls \
        --render-source-color --validation-only --val-limit 144
done
