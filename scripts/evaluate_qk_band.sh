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
out="${3:-$run/qk_band_20261203}"
geometry="$base/event_dvlt_realm_20k.pt"
scene="$base/octree_visibility_12k.pt"
events=/data/userwj/datasets/EventScape
f3="$deps/fast-feature-fields"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
lock="$run/epf-gpu$device.lock"
case "$phase" in
    smoke)
        stage=smoke; step=000024; short=(--val-limit 2)
        wide=(--sequences zurich_city_01_a --per-sequence 1)
        geometry_limit=(--limit 1)
        eventscape_geometry="$out/eventscape_geometry_smoke.json"
        if [[ "${EPF_QK_SMOKE_SHARE:-0}" == 1 ]]; then
            free=$(nvidia-smi --id="$device" --query-gpu=memory.free --format=csv,noheader,nounits)
            (( free >= 28000 ))
            lock="$run/epf-gpu$device-qk-smoke.lock"
        fi
        ;;
    validation)
        stage=train; step=012000; short=(--val-limit 144)
        wide=(--sequences zurich_city_01_{a,b,c,d,e,f}); geometry_limit=()
        eventscape_geometry="$out/eventscape_geometry_validation.json"
        sha256sum -c "$out/geometry_inputs.sha256"
        for arm in lowpass highpass; do
            (cd "$run/weight_backups/2026-12-03_qk_band/$arm" && sha256sum -c SHA256SUMS)
        done
        ;;
    *) exit 2 ;;
esac
test -s "$eventscape_geometry"
test -s "$out/dsec_geometry_validation_clips.json"
exec 9>"$lock"
flock 9
if [[ ! -s "$out/${stage}_audit.json" ]]; then
    python scripts/prepare_qk_band_scenes.py "$out" "$geometry" "$scene" "$stage" "$out/${stage}_audit.json"
fi
low="$out/lowpass_$stage/step_$step.pt"
high="$out/highpass_$stage/step_$step.pt"
for arm in lowpass highpass; do
    folder="$out/${arm}_$stage"
    candidate="$folder/frozen_scene.pt"
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$f3" "$geometry" "$folder/short_$phase" \
        --eventscape-root "$events" --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --head octree_pixel_visibility_only \
        --geometry predicted --known-source-intrinsics --target-offset 4 --steps 0 --validation-only \
        --report-source-depth --init-head "$candidate" --lpips --seed 11 "${short[@]}"
    if [[ ! -s "$folder/wide_$phase.json" ]]; then
        python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" "$f3" \
            "$candidate" "$folder/wide_$phase.json" --assets "$EPF_ASSETS" --report-source-geometry \
            --preview "$folder/wide_$phase.png" "${wide[@]}"
    fi
done
python -u evaluate_dsec_temporal_geometry.py "$EPF_DSEC" "$EPF_ASSETS" "$out/dsec_geometry_validation_clips.json" \
    "$f3" "$out/dsec_18_$phase.json" "$geometry" "$low" "$high" --qk-band-study \
    --lidar-reference "$run/dsec_temporal_geometry_lidar.json" "${geometry_limit[@]}"
python -u evaluate_eventscape_geometry.py "$events/Town05_val.zip" "$EPF_ASSETS" "$eventscape_geometry" \
    "$low" "$high" "$out/eventscape_18_$phase.json" --qk-original "$geometry" "${geometry_limit[@]}"
if [[ "$phase" == smoke ]]; then
    exit 0
fi
if [[ ! -s "$out/selection.json" ]]; then
    python scripts/summarize_qk_band.py "$out" results "$out/selection.json"
fi
mapfile -t selected < <(python -c 'import json,sys; print(*json.load(open(sys.argv[1]))["selected"], sep="\n", end="")' "$out/selection.json")
if (( ${#selected[@]} == 0 )); then
    exit 0
fi
for arm in original "${selected[@]}"; do
    candidate="$scene"
    [[ "$arm" == original ]] || candidate="$out/${arm}_train/frozen_scene.pt"
    folder="$out/${arm}_holdout"
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$f3" "$geometry" "$folder" \
        --eventscape-root "$events" --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --head octree_pixel_visibility_only \
        --geometry predicted --known-source-intrinsics --target-offset 4 --steps 0 --report-source-depth \
        --init-head "$candidate" --lpips --seed 11
    if [[ ! -s "$folder/wide_holdout.json" ]]; then
        python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" "$f3" \
            "$candidate" "$folder/wide_holdout.json" --assets "$EPF_ASSETS" --report-source-geometry \
            --sequences thun_00_a --preview "$folder/wide_holdout.png"
    fi
done
python -u evaluate_dsec_temporal_geometry.py "$EPF_DSEC" "$EPF_ASSETS" "$out/dsec_geometry_holdout_clips.json" \
    "$f3" "$out/dsec_18_holdout.json" "$geometry" "$low" "$high" --qk-band-study \
    --lidar-reference "$run/dsec_temporal_geometry_lidar.json"
python -u evaluate_eventscape_geometry.py "$events/Town05_test.zip" "$EPF_ASSETS" \
    "$run/eventscape_rgbd_cameras/geometry_test.json" "$low" "$high" "$out/eventscape_18_holdout.json" \
    --qk-original "$geometry"
if [[ ! -s "$out/holdout.json" ]]; then
    python scripts/summarize_qk_band.py "$out" results "$out/holdout.json" --holdout
fi
