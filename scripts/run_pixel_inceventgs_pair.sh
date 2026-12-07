#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
gpu=${1:?physical GPU 0 or 1}
case "$gpu" in 0|1) ;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="$gpu"
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/nvs_pixel_attributes_1207"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
lock="$run/epf-gpu$gpu.lock"
if [[ ${2:-} == spare-slot ]]; then lock="$run/epf-gpu$gpu-pixel-transfer.lock"; fi
exec 9>"$lock"
flock 9
python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$work/validation_audit.json"
for arm in control pixel; do
    folder="$work/inceventgs_pair_holdout/$arm"
    mkdir -p "$folder"
    for clip in dsec_thun_00_a_2 eventscape_town05_seq0_0 eventscape_town05_seq1_0; do
        dataset="$EPF_DSEC"
        if [[ "$clip" == eventscape_* ]]; then dataset=/data/userwj/datasets/EventScape/Town05_test.zip; fi
        python -u evaluate_inceventgs_pair.py "$run/inceventgs/$clip" "$run/inceventgs/${clip}_holdout14" \
            "$dataset" "$EPF_ASSETS" "$work/${arm}_train/step_012000.pt" "$folder/$clip.json" "$folder/$clip.png" \
            --zero-control
    done
done
