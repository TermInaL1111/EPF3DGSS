#!/usr/bin/env bash
# Independent 12k runs with identical initial GS tensors. No prior GS checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
case "${1:-}" in 224) gpu=0; arm=short;; 504) gpu=1; arm=visibility;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES=$gpu
run=/data/userwj/epf-runs
work="$run/nvs_504_1207"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
mkdir -p "$work"
if [[ ${2:-} == wait ]]; then
    while systemctl --user is-active --quiet "epf-1207-504-$arm-full.service" ||
          systemctl --user is-active --quiet "epf-1207-504-$arm-evaluate.service"; do sleep 180; done
fi
if [[ ${2:-} == parallel ]]; then
    systemctl --user is-active --quiet "epf-1207-504-$arm-full.service"
    exec 9>"$run/epf-gpu$gpu-scratch.lock"
else
    exec 9>"$run/epf-gpu$gpu.lock"
fi
flock 9
dest="$work/scratch$1"
sha256sum "$run/eventscape_realm_20k/geometry/latest.pt" > "$dest.sha256"
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$run/eventscape_realm_20k/geometry/latest.pt" "$dest" --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
    --geometry predicted --head octree_pixel_visibility_only --target-offset 4 --seed 11 --lr 1e-4 --lpips \
    --image-size "$1" --known-source-intrinsics --validation-only --steps 12000 --val-limit 144 --save-every 4000
