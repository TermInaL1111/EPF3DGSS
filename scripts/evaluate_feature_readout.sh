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
out="${3:-$run/feature_readout_20261203}"
cameras="$run/dsec_wide_nvs/cameras.json"
adapters="$run/gaussian_adapters_20261203"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
lock="$run/epf-gpu$device.lock"
case "$phase" in
    smoke)
        stage=smoke; step=000024; options=(--sequences zurich_city_01_a --per-sequence 1)
        if [[ "${EPF_FEATURE_SMOKE_SHARE:-0}" == 1 ]]; then
            available=$(nvidia-smi --id="$device" --query-gpu=memory.free --format=csv,noheader,nounits)
            (( available >= 16000 ))
            lock="$run/epf-gpu$device-feature-smoke.lock"
        fi
        ;;
    validation)
        stage=train; step=012000; options=(--sequences zurich_city_01_{a,b,c,d,e,f})
        (cd "$run/weight_backups/2026-12-03_feature_readout" && sha256sum -c SHA256SUMS)
        test -s "$adapters/control_train/val_012000.json"
        test -s "$adapters/control_train/wide_validation.json"
        ;;
    *) exit 2 ;;
esac
exec 9>"$lock"
flock 9
folder="$out/$stage"
scene="$folder/step_$step.pt"
wide="$folder/wide_$phase.json"
if [[ ! -s "$wide" ]]; then
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$cameras" "$deps/fast-feature-fields" \
        "$scene" "$wide" --assets "$EPF_ASSETS" --report-source-geometry \
        --preview "$folder/wide_$phase.png" "${options[@]}"
fi
if [[ "$phase" == smoke ]]; then
    python scripts/summarize_feature_readout.py "$out" results "$adapters" "$out/smoke_audit.json" --smoke
    exit 0
fi
if [[ ! -s "$out/selection.json" ]]; then
    python scripts/summarize_feature_readout.py "$out" results "$adapters" "$out/selection.json"
fi
if ! python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$out/selection.json"; then
    exit 0
fi
for arm in original feature_readout; do
    folder="$out/${arm}_holdout"
    candidate="$scene"
    head=octree_pixel_visibility_feature_readout
    if [[ "$arm" == original ]]; then
        candidate="$base/octree_visibility_12k.pt"
        head=octree_pixel_visibility_only
    fi
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "$base/event_dvlt_realm_20k.pt" "$folder" --eventscape-root /data/userwj/datasets/EventScape \
        --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
        --geometry predicted --known-source-intrinsics --target-offset 4 --head "$head" \
        --init-head "$candidate" --seed 11 --lpips --steps 0 --report-source-depth
    if [[ ! -s "$folder/wide_holdout.json" ]]; then
        python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$cameras" "$deps/fast-feature-fields" \
            "$candidate" "$folder/wide_holdout.json" --assets "$EPF_ASSETS" --sequences thun_00_a \
            --preview "$folder/wide_holdout.png" --report-source-geometry
    fi
done
if [[ ! -s "$out/holdout.json" ]]; then
    python scripts/summarize_feature_readout.py "$out" results "$adapters" "$out/holdout.json" --holdout
fi
