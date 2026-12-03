#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm="${1:?Specify subpixel or multiscale}"
step="${2:?Specify 4000 or 8000}"
gpu="${3:?Specify physical GPU 0 or 1}"
case "$arm" in
    subpixel) head=octree_pixel_visibility_subpixel ;;
    multiscale) head=octree_pixel_visibility_multiscale_frequency ;;
    *) exit 2 ;;
esac
case "$step" in 4000|8000) ;; *) exit 2 ;; esac
case "$gpu" in 0|1) export CUDA_VISIBLE_DEVICES="$gpu" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
base="$run/weight_backups/2026-12-02_photometric_sweep"
root="${4:-$run/gaussian_adapters_20261203}"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
checkpoint="$root/${arm}_train/step_00$step.pt"
test -s "$checkpoint"
lock="$run/epf-gpu$gpu.lock"
if [[ "${EPF_MILESTONE_SHARE:-0}" == 1 ]]; then
    available=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( available >= 20000 ))
    lock="$run/epf-gpu$gpu-milestone-replay.lock"
fi
exec 9>"$lock"
flock 9
sha256sum -c "$base/input_sha256.txt"
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$base/event_dvlt_realm_20k.pt" "$root/${arm}_replay_$step" --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
    --geometry predicted --known-source-intrinsics --target-offset 4 --head "$head" --init-head "$checkpoint" \
    --seed 11 --lpips --validation-only --report-source-depth --steps 0 --val-limit 144
