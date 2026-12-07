#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
gpu=${1:?physical GPU 0 or 1}
case "$gpu" in 0|1) ;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="$gpu"
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/nvs_head_224_1207"
base="$run/nvs_pixel_attributes_1207/pixel_train/step_012000.pt"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
lock="$run/epf-gpu$gpu.lock"
if [[ ${2:-} == spare-slot ]]; then lock="$run/epf-gpu$gpu-pixel-transfer.lock"; fi
exec 9>"$lock"
flock 9
for width in 224 504; do
    donor=504
    if [[ "$width" == 504 ]]; then donor=224; fi
    folder="$work/pixel_features_${width}_from_$donor"
    sha256sum "$base" "$run/dsec_temporal_cameras/val.json" \
        "$run/eventscape_rgbd_cameras/val.json" > "$folder.inputs.sha256"
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "$run/eventscape_realm_20k/geometry/latest.pt" "$folder" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --head octree_pixel_visibility_pixel_attributes \
        --geometry predicted --known-source-intrinsics --target-offset 4 --image-size "$width" --seed 11 --lpips \
        --lr 1e-4 --init-head "$base" --report-source-depth --steps 0 --val-limit 144 --validation-only \
        --feature-resolution "$donor"
done
