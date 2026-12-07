#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
case "${1:-}" in 0|1) export CUDA_VISIBLE_DEVICES="$1";; *) exit 2;; esac
run=/data/userwj/epf-runs
work="$run/nvs_504_1207"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
exec 9>"$run/epf-gpu$1.lock"
flock 9
for width in 224 504; do
    init="$run/visibility_fusion/visibility/step_012000.pt"
    if [[ $width == 504 ]]; then init="$work/visibility_train/step_012000.pt"; fi
    dest="$work/pairs$width"
    mkdir -p "$dest"
    for scene in dsec_thun_00_a_2 dsec_zurich_01_a_2 eventscape_town05_seq0_0 eventscape_town05_seq1_0; do
        root="$EPF_DSEC"
        if [[ $scene == eventscape* ]]; then root=/data/userwj/datasets/EventScape/Town05_test.zip; fi
        python -u evaluate_inceventgs_pair.py "$run/inceventgs/$scene" "$run/inceventgs/${scene}_holdout14" \
            "$root" "$EPF_ASSETS" "$init" "$dest/$scene.json" "$dest/$scene.png" --zero-control
    done
done
