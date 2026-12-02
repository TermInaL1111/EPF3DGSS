#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh

export CUDA_VISIBLE_DEVICES=1
deps=/data/userwj/projects/epf-deps
run=/data/userwj/epf-runs
backup="$run/weight_backups/2026-12-02_photometric_sweep"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
flight="$EPF_MVSEC/indoor_flying"
calib="$flight/calibration/camchain-imucam-indoor_flying.yaml"
out="$run/mvsec_color_adaptation_20261202"
mkdir -p "$out"
sha256sum -c "$backup/input_sha256.txt"
exec 9>"$run/epf-gpu1.lock"
flock 9

for arm in render_only source_aps; do
    extra=()
    if [[ "$arm" == source_aps ]]; then
        extra=(--leaf-color-weight .5)
    fi
    python -u train_dsec_gaussians.py "$flight" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "$backup/event_dvlt_realm_20k.pt" "$out/$arm" --mvsec-calibration "$calib" \
        --train indoor_flying4 --mvsec-validation-tail .25 --validation-only \
        --geometry predicted --known-source-intrinsics --head octree_pixel_visibility_only \
        --init-head "$backup/octree_visibility_12k.pt" --color-head-only --seed 11 --lr 1e-4 \
        --steps 1000 --save-every 500 --val-limit 24 --lpips "${extra[@]}" > "$out/$arm.log" 2>&1
done

for arm in render_only source_aps; do
    python -u dvlt_real_transfer.py "$flight" "$calib" "$EPF_ASSETS" "$out/$arm/step_001000.pt" \
        "$deps/fast-feature-fields" "$EPF_ASSETS/f3.pth" "$out/$arm.test.json" \
        --known-source-intrinsics --lpips > "$out/$arm.test.log" 2>&1
done
