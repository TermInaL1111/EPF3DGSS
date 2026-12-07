#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/nvs_504_1207/span_exposure"
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
initial="$run/nvs_504_1207/visibility_train/step_012000.pt"
manifest="$run/span_training_20261204/dsec_train.json"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
case "${1:-}" in short) gpu=0;; varying) gpu=1;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES=$gpu
if [[ ${2:-} == holdout ]]; then
    selected=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"] or "")' "$work/selection.json")
    if [[ "$1" != "$selected" ]]; then
        echo "No selected $1 exposure candidate"
        exit 0
    fi
    exec 9>"$run/epf-gpu$gpu.lock"
    flock 9
    for label in original "$selected"; do
        checkpoint="$initial"
        if [[ $label != original ]]; then checkpoint="$work/${selected}_train/step_012000.pt"; fi
        out="$work/holdout_$label"
        python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$out" \
            --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
            --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --head octree_pixel_visibility_only \
            --known-source-intrinsics --target-offset 4 --seed 11 --lpips --image-size 504 --init-head "$checkpoint" --steps 0
        python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
            "$deps/fast-feature-fields" "$checkpoint" "$out/wide.json" --assets "$EPF_ASSETS" \
            --report-source-geometry --preview "$out/wide.png" --sequences thun_00_a
    done
    exit 0
fi
case "${2:-}" in
    smoke) steps=24; val=4; save=24;;
    train) test -s "$work/smoke_audit.json"; steps=12000; val=144; save=4000;;
    *) exit 2;;
esac
mkdir -p "$work"
dest="$work/${1}_${2}"
exec 9>"$run/epf-gpu$gpu.lock"
flock 9
sha256sum "$geometry" "$initial" "$manifest" > "$dest.inputs.sha256"
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$dest" \
    --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
    --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --head octree_pixel_visibility_only \
    --known-source-intrinsics --target-offset 4 --seed 11 --lr 1e-4 --lpips --image-size 504 --init-head "$initial" \
    --exposure-only --validation-only --steps "$steps" --save-every "$save" --val-limit "$val" \
    --dsec-span-training "$manifest" --dsec-span-sources "$1"
if [[ $2 == train ]]; then
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$dest/step_012000.pt" "$dest/wide.json" --assets "$EPF_ASSETS" \
        --report-source-geometry --preview "$dest/wide.png" --sequences zurich_city_01_{a,b,c,d,e,f}
fi
