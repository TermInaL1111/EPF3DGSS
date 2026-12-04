#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm="${1:?Specify short or varying}"
phase="${2:?Specify smoke, validation or holdout}"
gpu="${3:?Specify physical GPU 0 or 1}"
case "$arm" in short|varying) ;; *) exit 2 ;; esac
case "$gpu" in 0|1) export CUDA_VISIBLE_DEVICES="$gpu" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
work="$run/span_exposure_combo_20261204"
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
case "$phase" in
    smoke)
        short=(--validation-only --val-limit 2)
        wide=(--sequences zurich_city_01_a --per-sequence 1)
        ;;
    validation)
        short=(--validation-only --val-limit 144)
        wide=(--sequences zurich_city_01_{a,b,c,d,e,f})
        test -s "$work/${arm}_smoke/audit.json"
        ;;
    holdout)
        python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' \
            "$work/${arm}_validation/audit.json"
        short=()
        wide=(--sequences thun_00_a)
        ;;
    *) exit 2 ;;
esac
out="$work/${arm}_$phase"
mkdir -p "$out"
exec 9>"$run/epf-gpu$gpu.lock"
flock 9
weights="$work/$arm.pt"
sha256sum -c "$base/input_sha256.txt"
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$base/event_dvlt_realm_20k.pt" "$out/short" --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
    --geometry predicted --known-source-intrinsics --target-offset 4 --head octree_pixel_visibility_feature_readout \
    --init-head "$weights" --seed 11 --lpips --report-source-depth --steps 0 "${short[@]}"
if [[ ! -s "$out/wide.json" ]]; then
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$weights" "$out/wide.json" --assets "$EPF_ASSETS" \
        --report-source-geometry --preview "$out/wide.png" "${wide[@]}"
fi
if [[ ! -s "$out/audit.json" ]]; then
    python scripts/summarize_span_exposure_combo.py "$work" results "$arm" "$phase" "$out/audit.json"
fi
