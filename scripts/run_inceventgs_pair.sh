#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
device="${EPF_INCEVENTGS_GPU:-0}"
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
run=/data/userwj/epf-runs
weights="$run/visibility_fusion/visibility/step_012000.pt"
case "${1:?Dataset is required}" in
    eventscape) scene=eventscape_town05_seq0_0; root=/data/userwj/datasets/EventScape/Town05_test.zip ;;
    dsec) scene=dsec_thun_00_a_2; root="$EPF_DSEC" ;;
    *) exit 2 ;;
esac
scene="${3:-$scene}"
fit_count="${4:-14}"
[[ "$fit_count" =~ ^[1-9][0-9]*$ ]]
if [[ ! "$scene" =~ ^[a-z0-9_]+$ || "$scene" != "$1"_* ]]; then
    exit 2
fi
clip="$run/inceventgs/$scene"
workspace="$run/inceventgs/${scene}_holdout$fit_count"
case "${2:-all}" in
    all)
        EPF_INCEVENTGS_GPU="$device" bash scripts/run_inceventgs_local.sh "$clip" "$workspace" check "$fit_count"
        EPF_INCEVENTGS_GPU="$device" bash scripts/run_inceventgs_local.sh "$clip" "$workspace" run "$fit_count"
        ;;
    score) ;;
    *) exit 2 ;;
esac
exec 9>"$run/epf-gpu$device.lock"
flock 9
python -u evaluate_inceventgs_pair.py "$clip" "$workspace" "$root" "$EPF_ASSETS" "$weights" \
    "$workspace/paired.json" "$workspace/paired.png"
