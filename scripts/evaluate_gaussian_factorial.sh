#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
phase="${1:?Specify smoke, diagnostic, validation or holdout}"
scope="${2:?Specify short, wide or all}"
device="${3:?Specify physical GPU 0 or 1}"
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
base="$run/weight_backups/2026-12-02_photometric_sweep"
deps=/data/userwj/projects/epf-deps
factory="${4:-$run/gaussian_factorial_20261203}"
source_runs="$run/gaussian_adapters_20261203"
geometry="$base/event_dvlt_realm_20k.pt"
f3="$deps/fast-feature-fields"
cameras="$run/dsec_wide_nvs/cameras.json"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
lock="$run/epf-gpu$device.lock"
case "$scope" in short|wide|all) ;; *) exit 2 ;; esac
case "$phase" in
    smoke)
        short=(--validation-only --val-limit 2)
        wide=(--sequences zurich_city_01_a --per-sequence 1)
        if [[ "${EPF_FACTORIAL_SMOKE_SHARE:-0}" == 1 ]]; then
            available=$(nvidia-smi --id="$device" --query-gpu=memory.free --format=csv,noheader,nounits)
            (( available >= 20000 ))
            lock="$run/epf-gpu$device-factorial.lock"
        fi
        ;;
    diagnostic|validation)
        if [[ "$phase" == diagnostic ]]; then
            available=$(nvidia-smi --id="$device" --query-gpu=memory.free --format=csv,noheader,nounits)
            (( available >= 32768 ))
            lock="$run/epf-gpu$device-factorial.lock"
        fi
        short=(--validation-only --val-limit 144)
        wide=(--sequences zurich_city_01_{a,b,c,d,e,f})
        ;;
    holdout)
        python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$factory/validation/comparison.json"
        short=()
        wide=(--sequences thun_00_a)
        ;;
    *) exit 2 ;;
esac
work="$factory/$phase"
mkdir -p "$work"
scene_stage="$work"
if [[ "$phase" == holdout ]]; then
    scene_stage="$factory/validation"
fi
if [[ ! -s "$scene_stage/scenes.json" ]]; then
    test "$phase" != holdout
    flag=()
    [[ "$phase" != smoke ]] || flag=(--smoke)
    [[ "$phase" != diagnostic ]] || flag=(--diagnostic)
    python scripts/prepare_gaussian_factorial.py "$source_runs" "$base/octree_visibility_12k.pt" \
        "$scene_stage/scenes" "$scene_stage/scenes.json" "${flag[@]}"
fi
if ! python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["eligible"])' "$scene_stage/scenes.json"; then
    exit 0
fi
exec 9>"$lock"
flock 9
for arm in control subpixel multiscale combined; do
    folder="$work/$arm"
    mkdir -p "$folder"
    weights="$scene_stage/scenes/$arm.pt"
    head=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["scenes"][sys.argv[2]]["head"])' "$scene_stage/scenes.json" "$arm")
    if [[ "$scope" == all || "$scope" == short ]]; then
        python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$f3" "$geometry" "$folder/short" \
            --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
            --dsec-temporal-cameras "$run/dsec_temporal_cameras" --head "$head" --geometry predicted \
            --known-source-intrinsics --target-offset 4 --steps 0 --report-source-depth --lpips --seed 11 \
            --init-head "$weights" "${short[@]}"
    fi
    if [[ "$scope" == all || "$scope" == wide ]]; then
        if [[ ! -s "$folder/wide.json" ]]; then
            python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$cameras" "$f3" "$weights" "$folder/wide.json" \
                --assets "$EPF_ASSETS" --report-source-geometry --preview "$folder/wide.png" "${wide[@]}"
        fi
    fi
done
