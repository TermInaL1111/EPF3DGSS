#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm="${1:?Specify query or aligned}"
phase="${2:?Specify smoke or train}"
device="${3:?Specify physical GPU 0 or 1}"
case "$arm" in query) supervision=() ;; aligned) supervision=(--source-raster-weight 0.5) ;; *) exit 2 ;; esac
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
work="${4:-$run/source_raster_color_20261204}"
f3="$deps/fast-feature-fields"
dsec="$run/dsec_temporal_cameras"
eventscape="$run/eventscape_rgbd_cameras"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
mkdir -p "$work"
exec 9>"$run/epf-gpu$device.lock"
flock 9
sha256sum -c "$base/input_sha256.txt"
case "$phase" in
    smoke)
        steps=24; snapshots=24; limit=2; wide=(--sequences zurich_city_01_a --per-sequence 1)
        ;;
    train)
        test -s "$work/smoke_audit.json"
        steps=12000; snapshots=4000; limit=144; wide=(--sequences zurich_city_01_{a,b,c,d,e,f})
        ;;
    *) exit 2 ;;
esac
out="$work/${arm}_$phase"
printf -v step '%06d' "$steps"
sha256sum "$dsec"/{train,val}.json "$eventscape"/{train,val}.json > "$out.cameras.sha256"
git rev-parse HEAD > "$out.revision"
common=("$EPF_DSEC" "$EPF_ASSETS" "$f3" "$base/event_dvlt_realm_20k.pt")
options=(--eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$eventscape"
         --dsec-temporal-cameras "$dsec" --geometry predicted --known-source-intrinsics --target-offset 4
         --head octree_pixel_visibility_source_raster --seed 11 --lpips --report-source-depth --validation-only)
python -u train_dsec_gaussians.py "${common[@]}" "$out" "${options[@]}" --source-raster-only \
    --init-head "$base/octree_visibility_12k.pt" --lr 1e-4 --steps "$steps" --val-limit "$limit" \
    --save-every "$snapshots" "${supervision[@]}"
weights="$out/step_$step.pt"
if [[ "$phase" == smoke ]]; then
    python -u train_dsec_gaussians.py "${common[@]}" "$work/${arm}_reload" "${options[@]}" \
        --init-head "$weights" --steps 0 --val-limit 2
fi
if [[ ! -s "$out/wide.json" ]]; then
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" "$f3" \
        "$weights" "$out/wide.json" --assets "$EPF_ASSETS" --report-source-geometry \
        --preview "$out/wide.png" "${wide[@]}"
fi
if [[ "$phase" == train ]]; then
    stash="$run/weight_backups/2026-12-04_source_raster_color/$arm"
    mkdir -p "$stash"
    cp --reflink=auto "$out/config.json" "$out"/step_*.pt "$stash/"
    (cd "$stash" && sha256sum config.json step_*.pt > SHA256SUMS && sha256sum -c SHA256SUMS)
fi
