#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/nvs_pixel_attributes_1207"
init="$run/nvs_504_1207/visibility_train/step_012000.pt"
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
arm=${1:?control or pixel}
phase=${2:?smoke, replay, train or holdout}
case "$arm" in
  control) gpu=0; head=octree_pixel_visibility_only; prior=short;;
  pixel) gpu=1; head=octree_pixel_visibility_pixel_attributes; prior=varying;;
  *) exit 2;;
esac
export CUDA_VISIBLE_DEVICES="$gpu"
case "$phase" in
  smoke) opts=(--steps 24 --val-limit 4 --save-every 24 --validation-only --mse-weight 1);;
  replay)
    init="$work/${arm}_smoke/step_000024.pt"
    opts=(--steps 0 --val-limit 4 --validation-only);;
  train)
    test -s "$work/smoke_audit.json"
    opts=(--steps 12000 --val-limit 144 --save-every 4000 --validation-only --mse-weight 1);;
  holdout)
    test -s "$work/validation_audit.json"
    init="$work/${arm}_train/step_012000.pt"
    opts=(--steps 0);;
  *) exit 2;;
esac
mkdir -p "$work"
lock="$run/epf-gpu$gpu.lock"
if systemctl --user is-active --quiet "epf-1207-scale-spanfit-$prior-train.service"; then
    lock="$run/epf-gpu$gpu-pixel-attributes.lock"
fi
exec 9>"$lock"
flock 9
dest="$work/${arm}_$phase"
sha256sum "$geometry" "$init" "$run/dsec_temporal_cameras/"{train,val,test}.json \
    "$run/eventscape_rgbd_cameras/"{train,val,test}.json > "$dest.inputs.sha256"
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$dest" \
    --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
    --dsec-temporal-cameras "$run/dsec_temporal_cameras" --head "$head" --geometry predicted \
    --known-source-intrinsics --target-offset 4 --image-size 504 --seed 11 --lpips --lr 1e-4 \
    --init-head "$init" --report-source-depth "${opts[@]}"
