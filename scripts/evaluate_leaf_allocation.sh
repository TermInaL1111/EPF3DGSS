#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
mode="${1:?Specify short or wide}"
phase="${2:?Specify smoke, validation or holdout}"
device="${3:?Specify physical GPU 0 or 1}"
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
f3="$deps/fast-feature-fields"
base="$run/weight_backups/2026-12-02_photometric_sweep"
out="${4:-$run/leaf_allocation_20261203}"
cameras="$run/dsec_wide_nvs/cameras.json"
geometry="$base/event_dvlt_realm_20k.pt"
scene="$base/octree_visibility_12k.pt"
width=${EPF_ALLOCATION_WIDTH:-224}
case "$width" in
    224) ;;
    504)
        geometry="$run/eventscape_realm_20k/geometry/latest.pt"
        scene="$run/nvs_504_1207/visibility_train/step_012000.pt"
        ;;
    *) exit 2;;
esac
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
lock="$run/epf-gpu$device.lock"
if [[ "${EPF_ALLOCATION_SHARE:-0}" == 1 ]]; then
    [[ "$phase" != holdout ]]
    free=$(nvidia-smi --id="$device" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free >= 20000 ))
    lock="$run/epf-gpu$device-allocation.lock"
fi
case "$phase" in
    smoke) short=(--validation-only --val-limit 2); wide=(--sequences zurich_city_01_a --per-sequence 1) ;;
    validation) short=(--validation-only --val-limit 144); wide=(--sequences zurich_city_01_{a,b,c,d,e,f}) ;;
    holdout)
        python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$out/validation/comparison.json"
        short=(); wide=(--sequences thun_00_a)
        ;;
    *) exit 2 ;;
esac
exec 9>"$lock"
flock 9
sha256sum -c "$base/input_sha256.txt"
mkdir -p "$out/$phase"
out="$out/$phase"
case "$mode" in
    short)
        split=val
        [[ "$phase" != holdout ]] || split=test
        sha256sum "$run/dsec_temporal_cameras/$split.json" "$run/eventscape_rgbd_cameras/$split.json" \
            "$geometry" "$scene" > "$out/short.sha256"
        python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$f3" "$geometry" "$out/short" \
            --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
            --dsec-temporal-cameras "$run/dsec_temporal_cameras" --head octree_pixel_visibility_only \
            --geometry predicted --known-source-intrinsics --target-offset 4 --steps 0 --image-size "$width" \
            --report-source-depth --leaf-allocation-study --init-head "$scene" --lpips --seed 11 "${short[@]}"
        ;;
    wide)
        if [[ ! -s "$out/wide.json" ]]; then
            python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$cameras" "$f3" "$scene" \
                "$out/wide.json" --assets "$EPF_ASSETS" --report-source-geometry --leaf-allocation-study \
                --preview "$out/wide.png" "${wide[@]}"
        fi
        ;;
    *) exit 2 ;;
esac
