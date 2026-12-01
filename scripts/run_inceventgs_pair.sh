#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=0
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
if [[ ! "$scene" =~ ^[a-z0-9_]+$ || "$scene" != "$1"_* ]]; then
    exit 2
fi
clip="$run/inceventgs/$scene"
workspace="$run/inceventgs/${scene}_holdout14"
case "${2:-all}" in
    all)
        bash scripts/run_inceventgs_local.sh "$clip" "$workspace" check 14
        bash scripts/run_inceventgs_local.sh "$clip" "$workspace" run 14
        ;;
    score) ;;
    *) exit 2 ;;
esac
exec 9>"$run/epf-gpu0.lock"
flock 9
python -u evaluate_inceventgs_pair.py "$clip" "$workspace" "$root" "$EPF_ASSETS" "$weights" \
    "$workspace/paired.json" "$workspace/paired.png"
