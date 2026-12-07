#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
root="$run/nvs_504_1207"
work="$root/scale"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
arm=${1:?depth, joint, span-short or span-varying}
span=()
case "$arm" in
    depth) gpu=0; rendering=();;
    joint) gpu=1; rendering=(--depth-gauge-render-weight 32);;
    span-short|span-varying)
        arm=${arm#span-}
        work="$root/scale_span_training"
        gpu=0
        if [[ $arm == varying ]]; then gpu=1; fi
        rendering=(--depth-gauge-render-weight 32)
        span=(--dsec-span-training "$run/span_training_20261204/dsec_train.json" --dsec-span-sources "$arm")
        ;;
    *) exit 2;;
esac
export CUDA_VISIBLE_DEVICES=$gpu
init="$root/visibility_train/step_012000.pt"
train=(--depth-gauge-training scale "${rendering[@]}" "${span[@]}")
case "${2:-}" in
    smoke) steps=24; limit=4; save=24;;
    base) steps=0; limit=4; save=0; train=();;
    replay) steps=0; limit=4; save=0; train=(); init="$work/${arm}_smoke/step_000024.pt";;
    train) steps=12000; limit=144; save=4000; test -s "$work/smoke.json";;
    *) exit 2;;
esac
dest="$work/${arm}_${2}"
mkdir -p "$work"
exec 9>"$run/epf-gpu$gpu.lock"
flock 9
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
sha256sum "$geometry" "$init" > "$dest.inputs.sha256"
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$dest" \
    --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
    --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --head octree_pixel_visibility_only \
    --target-offset 4 --seed 11 --lr 1e-4 --lpips --image-size 504 --init-head "$init" --known-source-intrinsics \
    --validation-only --report-source-depth --steps "$steps" --val-limit "$limit" --save-every "$save" "${train[@]}"
if [[ "$2" == train ]]; then
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$dest/step_012000.pt" "$dest/wide.json" --assets "$EPF_ASSETS" \
        --report-source-geometry --preview "$dest/wide.png" --sequences zurich_city_01_{a,b,c,d,e,f}
fi
