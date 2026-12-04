#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
fraction="${1:?Specify 0.25 or 0.5}"
stage="${2:?Specify smoke or validation}"
gpu="${3:?Specify physical GPU 0 or 1}"
case "$fraction" in 0.25|0.5) ;; *) exit 2 ;; esac
case "$gpu" in 0|1) export CUDA_VISIBLE_DEVICES="$gpu" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
source_work="$run/source_raster_color_20261204"
work="${4:-$run/source_raster_blend_20261204}"
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
lock="$run/epf-gpu$gpu.lock"
case "$stage" in
    smoke)
        step=4000; limit=2; wide=(--sequences zurich_city_01_a --per-sequence 1)
        available=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        (( available >= 32000 ))
        lock="$run/epf-gpu$gpu-source-blend-smoke.lock"
        ;;
    validation)
        step=12000; limit=144; wide=(--sequences zurich_city_01_{a,b,c,d,e,f})
        test -s "$work/${fraction}_smoke/short/val_000000.json"
        test -s "$work/${fraction}_smoke/wide.json"
        test -s "$source_work/selection.json"
        ;;
    *) exit 2 ;;
esac
exec 9>"$lock"
flock 9
out="$work/${fraction}_$stage"
mkdir -p "$out"
printf -v snapshot 'step_%06d.pt' "$step"
weights="$out/blend.pt"
python scripts/prepare_source_raster_blend.py "$fraction" "$source_work/query_train/$snapshot" \
    "$source_work/aligned_train/$snapshot" "$weights" > "$out/weights.json"
if [[ ! -s "$out/short/val_000000.json" ]]; then
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "$base/event_dvlt_realm_20k.pt" "$out/short" --eventscape-root /data/userwj/datasets/EventScape \
        --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
        --geometry predicted --known-source-intrinsics --target-offset 4 --head octree_pixel_visibility_source_raster \
        --init-head "$weights" --seed 11 --lpips --report-source-depth --report-source-raster \
        --validation-only --steps 0 --val-limit "$limit"
fi
if [[ ! -s "$out/wide.json" ]]; then
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" "$deps/fast-feature-fields" \
        "$weights" "$out/wide.json" --assets "$EPF_ASSETS" --report-source-geometry --preview "$out/wide.png" "${wide[@]}"
fi
