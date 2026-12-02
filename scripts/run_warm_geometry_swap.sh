#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=1
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
out="${1:-$run/warm_geometry_swap_factors_20261202}"
mkdir -p "$out"
exec 9>"$run/epf-gpu1.lock"
flock 9
baseline="$run/weight_backups/2026-12-02_photometric_sweep/octree_visibility_12k.pt"
candidate="$run/warm_geometry_refinement_20261202/depth_pose/frozen_scene.pt"
cameras="$run/dsec_wide_nvs/cameras.json"
common=(epf "$EPF_DSEC" "$cameras" "$deps/fast-feature-fields" "$baseline")
options=(--assets "$EPF_ASSETS" --geometry-swap "$candidate")
python -u evaluate_dsec_wide_nvs.py "${common[@]}" "$out/smoke.json" "${options[@]}" \
    --sequences thun_00_a --per-sequence 1 > "$out/smoke.log" 2>&1
python -u evaluate_dsec_wide_nvs.py "${common[@]}" "$out/dsec.json" "${options[@]}" \
    --preview "$out/same_window.png" > "$out/dsec.log" 2>&1
