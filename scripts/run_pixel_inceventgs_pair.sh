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
scope=${3:-strict-pair}
if [[ "$scope" == strict-pair-224 || "$scope" == validation-gauge-224 || "$scope" == strict-gauge-224 ]]; then
    work="$run/nvs_head_224_1207"
fi
python -c 'import json,sys; report = json.load(open(sys.argv[1])); sys.exit(not (report["selected"] and "pixel" in report))' "$work/validation_audit.json"
if [[ "$scope" == validation-gauge-* ]]; then
    folder="$work/inceventgs_gauge_validation"
    mkdir -p "$folder"
    for clip in dsec_zurich_01_a_2 dsec_zurich_01_b_2 dsec_zurich_city_01_c_2; do
        prefix=14
        if [[ "$clip" == dsec_zurich_city_01_c_2 ]]; then prefix=28; fi
        python -u evaluate_inceventgs_pair.py "$run/inceventgs/$clip" "$run/inceventgs/${clip}_holdout$prefix" \
            "$EPF_DSEC" "$EPF_ASSETS" "$work/pixel_train/step_012000.pt" "$folder/$clip.json" "$folder/$clip.png" \
            --zero-control --audit-orientation-gauge
    done
    exit 0
fi
if [[ "$scope" == validation-views || "$scope" == validation-views-extended ]]; then
    counts=(13 7 4)
    clips=(dsec_zurich_01_a_2 dsec_zurich_01_b_2)
    result=inceventgs_view_validation
    prefix=14
    if [[ "$scope" == validation-views-extended ]]; then
        counts=(27 13 4)
        clips=(dsec_zurich_city_01_c_2)
        result=inceventgs_view_validation_extended
        prefix=28
    fi
    for views in "${counts[@]}"; do
        folder="$work/$result/$views"
        mkdir -p "$folder"
        for clip in "${clips[@]}"; do
            python -u evaluate_inceventgs_pair.py "$run/inceventgs/$clip" "$run/inceventgs/${clip}_holdout$prefix" \
                "$EPF_DSEC" "$EPF_ASSETS" "$work/pixel_train/step_012000.pt" "$folder/$clip.json" "$folder/$clip.png" \
                --zero-control --epf-gs-view-count "$views"
        done
    done
    exit 0
fi
arms=(control pixel)
options=(--zero-control)
if [[ "$scope" == strict-gauge-224 || "$scope" == strict-gauge-504 ]]; then
    arms=(pixel)
    options+=(--audit-orientation-gauge all)
else
    [[ "$scope" == strict-pair || "$scope" == strict-pair-224 ]]
fi
for arm in "${arms[@]}"; do
    folder="$work/inceventgs_pair_holdout/$arm"
    if [[ "${#options[@]}" -gt 1 ]]; then folder="$work/inceventgs_gauge_holdout"; fi
    mkdir -p "$folder"
    for clip in dsec_thun_00_a_2 eventscape_town05_seq0_0 eventscape_town05_seq1_0; do
        dataset="$EPF_DSEC"
        if [[ "$clip" == eventscape_* ]]; then dataset=/data/userwj/datasets/EventScape/Town05_test.zip; fi
        python -u evaluate_inceventgs_pair.py "$run/inceventgs/$clip" "$run/inceventgs/${clip}_holdout14" \
            "$dataset" "$EPF_ASSETS" "$work/${arm}_train/step_012000.pt" "$folder/$clip.json" "$folder/$clip.png" \
            "${options[@]}"
    done
done
