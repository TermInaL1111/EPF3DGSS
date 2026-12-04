#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm="${1:?Specify shape or scale}"
phase="${2:?Specify smoke, reload or train}"
device="${3:?Specify physical GPU 0 or 1}"
case "$arm" in shape|scale) ;; *) exit 2 ;; esac
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
render_weight="${EPF_DEPTH_RENDER_WEIGHT:-}"
project="${EPF_DEPTH_RENDER_PROJECT:-0}"
study=depth_gauge_20261203
backup_study=2026-12-03_depth_gauge
if [[ -n "$render_weight" ]]; then
    study="${arm}_render_20261204"
    backup_study="2026-12-04_${arm}_render"
    if [[ "$project" == 1 ]]; then
        [[ "$arm" == shape ]]
        study=shape_render_projected_20261204
        backup_study=2026-12-04_shape_render_projected
    fi
fi
out="${4:-$run/$study}"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
mkdir -p "$out"
dest="$out/${arm}_$phase"
initial="$base/octree_visibility_12k.pt"
lock="$run/epf-gpu$device.lock"
case "$phase" in
    smoke)
        steps=24; limit=2; save=24
        adapter=(--depth-gauge-training "$arm")
        ;;
    reload)
        steps=0; limit=2; save=0
        adapter=()
        initial="$out/${arm}_smoke/step_000024.pt"
        test -s "$initial"
        ;;
    train)
        steps=12000; limit=144; save=4000
        adapter=(--depth-gauge-training "$arm")
        test -s "$out/${arm}_reload/val_000000.json"
        ;;
    *) exit 2 ;;
esac
if [[ -n "$render_weight" && "$phase" != reload ]]; then
    adapter+=(--depth-gauge-render-weight "$render_weight")
    if [[ "$project" == 1 ]]; then adapter+=(--depth-gauge-project-render-gradients); fi
fi
if [[ "${EPF_DEPTH_SMOKE_SHARE:-0}" == 1 && "$phase" != train ]]; then
    free=$(nvidia-smi --id="$device" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free >= 16000 ))
    lock="$run/epf-gpu$device-depth-smoke.lock"
fi
exec 9>"$lock"
flock 9
sha256sum -c "$base/input_sha256.txt"
manifests=("$run/dsec_temporal_cameras" "$run/eventscape_rgbd_cameras")
sha256sum "${manifests[0]}"/{train,val}.json "${manifests[1]}"/{train,val}.json > "$dest.cameras.sha256"
git rev-parse HEAD > "$dest.revision"
time python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$base/event_dvlt_realm_20k.pt" "$dest" --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "${manifests[1]}" --dsec-temporal-cameras "${manifests[0]}" \
    --geometry predicted --known-source-intrinsics --target-offset 4 --head octree_pixel_visibility_only \
    --init-head "$initial" --seed 11 --lpips --lr 1e-4 --validation-only --steps "$steps" \
    --val-limit "$limit" --save-every "$save" "${adapter[@]}"
if [[ "$phase" == train ]]; then
    stash="$run/weight_backups/$backup_study/$arm"
    mkdir -p "$stash"
    cp --reflink=auto "$dest/config.json" "$dest"/step_*.pt "$stash/"
    (cd "$stash" && sha256sum config.json step_*.pt > SHA256SUMS && sha256sum -c SHA256SUMS)
fi
