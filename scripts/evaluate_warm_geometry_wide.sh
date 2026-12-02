#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=1
run=/data/userwj/epf-runs
out="$run/warm_geometry_refinement_20261202"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
exec 9>"$run/epf-gpu1.lock"
flock 9
test -s "$out/evaluation_weights.json"
cameras="$run/dsec_wide_nvs/cameras.json"
for arm in depth depth_pose; do
    path="$out/$arm"
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$cameras" \
        "$deps/fast-feature-fields" "$path/frozen_scene.pt" "$path/dsec_wide.json" \
        --assets "$EPF_ASSETS" --preview "$path/dsec_wide.png"
done
python scripts/summarize_warm_geometry_wide.py "$out" results/nvs_geometry_controls/dsec.json \
    "$cameras" "$out/dsec_wide_comparison.json"
flight="$EPF_MVSEC/indoor_flying"
python -u evaluate_mvsec_geometry.py "$flight" "$flight/calibration/camchain-imucam-indoor_flying.yaml" \
    "$EPF_ASSETS" "$deps/fast-feature-fields" \
    "$run/weight_backups/2026-12-02_photometric_sweep/event_dvlt_realm_20k.pt" \
    "$out/mvsec_original_geometry.json" --full-fov --count 24
