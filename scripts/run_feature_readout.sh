#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
phase="${1:?Specify smoke, reload or train}"
device="${2:?Specify physical GPU 0 or 1}"
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
base="$run/weight_backups/2026-12-02_photometric_sweep"
out="${3:-$run/feature_readout_20261203}"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
mkdir -p "$out"
initial="$base/octree_visibility_12k.pt"
case "$phase" in
    smoke) steps=24; limit=2; save=24; flags=(--feature-readout-only) ;;
    reload)
        steps=0; limit=2; save=0; flags=()
        initial="$out/smoke/step_000024.pt"
        test -s "$initial"
        ;;
    train)
        steps=12000; limit=144; save=4000; flags=(--feature-readout-only)
        test -s "$out/smoke_audit.json"
        ;;
    *) exit 2 ;;
esac
lock="$run/epf-gpu$device.lock"
if [[ "${EPF_FEATURE_SMOKE_SHARE:-0}" == 1 && "$phase" != train ]]; then
    available=$(nvidia-smi --id="$device" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( available >= 16000 ))
    lock="$run/epf-gpu$device-feature-smoke.lock"
fi
exec 9>"$lock"
flock 9
sha256sum -c "$base/input_sha256.txt"
dsec="$run/dsec_temporal_cameras"
eventscape="$run/eventscape_rgbd_cameras"
sha256sum "$dsec"/{train,val}.json "$eventscape"/{train,val}.json > "$out/$phase.cameras.sha256"
git rev-parse HEAD > "$out/$phase.revision"
time python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$base/event_dvlt_realm_20k.pt" "$out/$phase" --eventscape-root /data/userwj/datasets/EventScape \
    --eventscape-cameras "$eventscape" --dsec-temporal-cameras "$dsec" --geometry predicted \
    --known-source-intrinsics --target-offset 4 --head octree_pixel_visibility_feature_readout \
    --init-head "$initial" --seed 11 --lpips --lr 1e-4 --validation-only --report-source-depth \
    --steps "$steps" --val-limit "$limit" --save-every "$save" "${flags[@]}"
if [[ "$phase" == train ]]; then
    stash="$run/weight_backups/2026-12-03_feature_readout"
    mkdir -p "$stash"
    cp --reflink=auto "$out/$phase/config.json" "$out/$phase"/step_*.pt "$stash/"
    (cd "$stash" && sha256sum config.json step_*.pt > SHA256SUMS && sha256sum -c SHA256SUMS)
fi
