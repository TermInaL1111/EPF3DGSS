#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
donor="${EPF_FEATURE_SWAP_DONOR:-$run/warm_geometry_refinement_20261202/depth_pose/frozen_scene.pt}"
cameras="$run/dsec_wide_nvs/cameras.json"
mode="${1:?Specify short or wide}"
phase="${2:?Specify smoke, validation, or holdout}"
out="${3:-$run/dvlt_feature_swap_20261203}"
case "$mode" in
    short) export CUDA_VISIBLE_DEVICES=0 ;;
    wide) export CUDA_VISIBLE_DEVICES=1 ;;
    *) exit 2 ;;
esac
case "${EPF_FEATURE_SWAP_GPU:-$CUDA_VISIBLE_DEVICES}" in
    0|1) export CUDA_VISIBLE_DEVICES="${EPF_FEATURE_SWAP_GPU:-$CUDA_VISIBLE_DEVICES}" ;;
    *) exit 2 ;;
esac
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
out="$out/$phase"
mkdir -p "$out"
lock="$run/epf-gpu$CUDA_VISIBLE_DEVICES.lock"
if [[ "$phase" == smoke && "${EPF_FEATURE_SWAP_SMOKE_SHARE:-0}" == 1 ]]; then
    available=$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( available >= 24000 ))
    lock="$run/epf-gpu$CUDA_VISIBLE_DEVICES-qk-feature-smoke.lock"
fi
if [[ "$phase" == validation && "${EPF_FEATURE_SWAP_VALIDATION_SHARE:-0}" == 1 ]]; then
    available=$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( available >= 32000 ))
    lock="$run/epf-gpu$CUDA_VISIBLE_DEVICES-qk-feature-validation.lock"
fi
exec 9>"$lock"
flock 9
sha256sum -c "$base/input_sha256.txt"
weights=("$base/event_dvlt_realm_20k.pt" "$base/octree_visibility_12k.pt" "$donor")
manifests=("$run/dsec_temporal_cameras" "$run/eventscape_rgbd_cameras")
case "$phase" in
    smoke) short=(--validation-only --val-limit 2); wide=(--sequences zurich_city_01_a --per-sequence 1) ;;
    validation) short=(--validation-only --val-limit 144); wide=(--sequences zurich_city_01_{a,b,c,d,e,f}) ;;
    holdout)
        python -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["selected"] else 1)' \
            "$out/../validation/comparison.json"
        short=(); wide=(--sequences thun_00_a)
        ;;
    *) exit 2 ;;
esac
if [[ "$mode" == short ]]; then
    split=val
    [[ "$phase" != holdout ]] || split=test
    sha256sum "${weights[@]}" "${manifests[0]}/$split.json" "${manifests[1]}/$split.json" > "$out/short.sha256"
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "${weights[0]}" "$out/short" --eventscape-root /data/userwj/datasets/EventScape \
        --eventscape-cameras "${manifests[1]}" --dsec-temporal-cameras "${manifests[0]}" \
        --geometry predicted --known-source-intrinsics --target-offset 4 --head octree_pixel_visibility_only \
        --seed 11 --lpips --steps 0 --init-head "${weights[1]}" --feature-swap "$donor" "${short[@]}"
else
    sha256sum "${weights[@]}" "$cameras" > "$out/wide.sha256"
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$cameras" "$deps/fast-feature-fields" \
        "${weights[1]}" "$out/wide.json" --assets "$EPF_ASSETS" --feature-swap "$donor" \
        --preview "$out/wide.png" "${wide[@]}"
fi
