#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm="${1:?Specify control, subpixel or multiscale}"
phase="${2:?Specify smoke or train}"
device="${3:?Specify physical GPU 0 or 1}"
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac
case "$arm" in
    control) head=octree_pixel_visibility_only ;;
    subpixel) head=octree_pixel_visibility_subpixel ;;
    multiscale) head=octree_pixel_visibility_multiscale_frequency ;;
    *) exit 2 ;;
esac
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
backup="$run/weight_backups/2026-12-02_photometric_sweep"
out="${4:-$run/gaussian_adapters_20261203}"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
mkdir -p "$out"
exec 9>"$run/epf-gpu$device.lock"
flock 9
sha256sum -c "$backup/input_sha256.txt"
case "$phase" in
    smoke) steps=24; val_limit=2; save=24 ;;
    train)
        test -s "$out/${arm}_smoke/val_000024.json"
        steps=12000; val_limit=144; save=4000
        ;;
    *) exit 2 ;;
esac
dest="$out/${arm}_$phase"
manifests=("$run/dsec_temporal_cameras" "$run/eventscape_rgbd_cameras")
if [[ "$phase" == train ]]; then
    sha256sum "${manifests[0]}"/{train,val}.json "${manifests[1]}"/{train,val}.json > "$dest.cameras.sha256"
    git rev-parse HEAD > "$dest.revision"
fi
time python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$backup/event_dvlt_realm_20k.pt" "$dest" --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "${manifests[1]}" --dsec-temporal-cameras "${manifests[0]}" \
    --geometry predicted --known-source-intrinsics --target-offset 4 --head "$head" \
    --init-head "$backup/octree_visibility_12k.pt" --seed 11 --lpips --lr 1e-4 \
    --validation-only --gaussian-adapter-only --steps "$steps" --val-limit "$val_limit" --save-every "$save"
if [[ "$phase" == train ]]; then
    stash="$run/weight_backups/2026-12-03_gaussian_adapters/$arm"
    mkdir -p "$stash"
    cp --reflink=auto "$dest/config.json" "$dest"/step_*.pt "$stash/"
    (cd "$stash" && sha256sum config.json step_*.pt > SHA256SUMS && sha256sum -c SHA256SUMS)
fi
