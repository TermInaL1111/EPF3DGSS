#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm="${1:?Specify original, query or aligned}"
step="${2:?Specify 24, 4000, 8000 or 12000}"
device="${3:?Specify physical GPU 0 or 1}"
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac
case "$step" in 24) stage=smoke; limit=2 ;; 4000|8000|12000) stage=train; limit=144 ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
work="${4:-$run/source_raster_color_20261204}"
out="$work/details_$step/$arm"
mkdir -p "$out"
head=octree_pixel_visibility_only
weights="$base/octree_visibility_12k.pt"
case "$arm" in
    original) ;;
    query|aligned)
        head=octree_pixel_visibility_source_raster
        printf -v snapshot 'step_%06d.pt' "$step"
        weights="$work/${arm}_$stage/$snapshot"
        ;;
    *) exit 2 ;;
esac
test -s "$weights"
lock="$run/epf-gpu$device.lock"
if [[ "${EPF_SOURCE_DETAILS_SHARE:-0}" == 1 ]]; then
    available=$(nvidia-smi --id="$device" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( available >= 32000 ))
    lock="$run/epf-gpu$device-source-details.lock"
fi
exec 9>"$lock"
flock 9
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
sha256sum "$weights" "$run/dsec_temporal_cameras/val.json" "$run/eventscape_rgbd_cameras/val.json" > "$out/inputs.sha256"
arguments=(
    "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields"
    "$base/event_dvlt_realm_20k.pt" "$out/evaluation" --eventscape-root /data/userwj/datasets/EventScape
    --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras"
    --geometry predicted --known-source-intrinsics --target-offset 4 --head "$head" --init-head "$weights"
    --seed 11 --lpips --report-source-depth --report-source-raster --validation-only --steps 0 --val-limit "$limit"
)
python -u train_dsec_gaussians.py "${arguments[@]}"
sha256sum -c "$out/inputs.sha256"
