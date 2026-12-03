#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm="${1:?Specify short or varying}"
step="${2:?Specify 4000 or 8000}"
gpu="${3:?Specify physical GPU 0 or 1}"
case "$arm" in short|varying) ;; *) exit 2 ;; esac
case "$step" in 4000|8000) ;; *) exit 2 ;; esac
case "$gpu" in 0|1) export CUDA_VISIBLE_DEVICES="$gpu" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
work="${4:-$run/span_training_20261204}"
printf -v snapshot 'step_%06d.pt' "$step"
candidate="$work/${arm}_train/$snapshot"
test -s "$candidate"
out="$work/${arm}_milestone_$step"
mkdir -p "$out"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
lock="$run/epf-gpu$gpu.lock"
if [[ "${EPF_SPAN_REPLAY_SHARE:-0}" == 1 ]]; then
    available=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( available >= 32000 ))
    lock="$run/epf-gpu$gpu-span-replay.lock"
fi
exec 9>"$lock"
flock 9
sha256sum -c "$base/input_sha256.txt"
cameras="$run/dsec_wide_nvs/cameras.json"
sha256sum "$candidate" "$cameras" "$run/dsec_temporal_cameras/val.json" \
    "$run/eventscape_rgbd_cameras/val.json" > "$out/inputs.sha256"
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$base/event_dvlt_realm_20k.pt" "$out/short" --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
    --geometry predicted --known-source-intrinsics --target-offset 4 --head octree_pixel_visibility_feature_readout \
    --init-head "$candidate" --seed 11 --lpips --validation-only --report-source-depth --steps 0 --val-limit 144
python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$cameras" "$deps/fast-feature-fields" \
    "$candidate" "$out/wide.json" --assets "$EPF_ASSETS" --report-source-geometry \
    --preview "$out/wide.png" --sequences zurich_city_01_{a,b,c,d,e,f}
sha256sum -c "$out/inputs.sha256"
