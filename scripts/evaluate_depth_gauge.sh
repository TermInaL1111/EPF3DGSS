#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
phase="${1:?Specify smoke or validation}"
device="${2:?Specify physical GPU 0 or 1}"
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
control="$run/depth_gauge_20261203"
out="${3:-$control}"
arms=(shape scale)
summary=()
backup_study=2026-12-03_depth_gauge
if [[ -n "${EPF_DEPTH_RENDER_WEIGHT:-}" ]]; then
    render_arm="${EPF_DEPTH_RENDER_ARM:-scale}"
    case "$render_arm" in
        scale) [[ "$EPF_DEPTH_RENDER_WEIGHT" == 32 ]]; summary=(--scale-control "$control") ;;
        shape) summary=(--shape-control "$control" --shape-render-weight "$EPF_DEPTH_RENDER_WEIGHT") ;;
        *) exit 2 ;;
    esac
    out="${3:-$run/${render_arm}_render_20261204}"
    arms=("$render_arm")
    backup_study="2026-12-04_${render_arm}_render"
    if [[ "${EPF_DEPTH_RENDER_PROJECT:-0}" == 1 ]]; then
        [[ "$render_arm" == shape ]]
        out="${3:-$run/shape_render_projected_20261204}"
        backup_study=2026-12-04_shape_render_projected
        summary+=(--projected-render-gradients)
    fi
fi
cameras="$run/dsec_wide_nvs/cameras.json"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
lock="$run/epf-gpu$device.lock"
case "$phase" in
    smoke)
        suffix=smoke; step=000024; options=(--sequences zurich_city_01_a --per-sequence 1)
        if [[ "${EPF_DEPTH_SMOKE_SHARE:-0}" == 1 ]]; then
            free=$(nvidia-smi --id="$device" --query-gpu=memory.free --format=csv,noheader,nounits)
            (( free >= 16000 ))
            lock="$run/epf-gpu$device-depth-smoke.lock"
        fi
        ;;
    validation)
        suffix=train; step=012000; options=(--sequences zurich_city_01_{a,b,c,d,e,f})
        for arm in "${arms[@]}"; do
            test -s "$out/${arm}_train/val_012000.json"
            (cd "$run/weight_backups/$backup_study/$arm" && sha256sum -c SHA256SUMS)
        done
        ;;
    *) exit 2 ;;
esac
exec 9>"$lock"
flock 9
for arm in "${arms[@]}"; do
    folder="$out/${arm}_$suffix"
    if [[ ! -s "$folder/wide_$phase.json" ]]; then
        python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$cameras" "$deps/fast-feature-fields" \
            "$folder/step_$step.pt" "$folder/wide_$phase.json" --assets "$EPF_ASSETS" \
            --preview "$folder/wide_$phase.png" --report-source-geometry "${options[@]}"
    fi
done
if [[ "$phase" == smoke ]]; then
    python scripts/summarize_depth_gauge.py "$out" results "$out/smoke_audit.json" --smoke "${summary[@]}"
    exit 0
fi
if [[ ! -s "$out/selection.json" ]]; then
    python scripts/summarize_depth_gauge.py "$out" results "$out/selection.json" "${summary[@]}"
fi
mapfile -t selected < <(python -c 'import json,sys; print(*json.load(open(sys.argv[1]))["selected"], sep="\n", end="")' "$out/selection.json")
if (( ${#selected[@]} == 0 )); then
    exit 0
fi
for arm in original "${selected[@]}"; do
    scene="$base/octree_visibility_12k.pt"
    [[ "$arm" == original ]] || scene="$out/${arm%_render}_train/step_012000.pt"
    folder="$out/${arm}_holdout"
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "$base/event_dvlt_realm_20k.pt" "$folder" --eventscape-root /data/userwj/datasets/EventScape \
        --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
        --geometry predicted --known-source-intrinsics --target-offset 4 --head octree_pixel_visibility_only \
        --init-head "$scene" --seed 11 --lpips --steps 0 --report-source-depth
    if [[ ! -s "$folder/wide_holdout.json" ]]; then
        python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$cameras" "$deps/fast-feature-fields" \
            "$scene" "$folder/wide_holdout.json" --assets "$EPF_ASSETS" --sequences thun_00_a \
            --preview "$folder/wide_holdout.png" --report-source-geometry
    fi
done
if [[ ! -s "$out/holdout.json" ]]; then
    python scripts/summarize_depth_gauge.py "$out" results "$out/holdout.json" --holdout
fi
