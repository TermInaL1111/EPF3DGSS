#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/ray_spatial_queries_1210"
out="$work/attribute_factorial"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
exec 9>"$run/epf-gpu0.lock"
flock 9
mkdir -p "$out"
python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
    "$deps/fast-feature-fields" "$run/ray_research_504_1209/spatial_control_train/step_012000.pt" "$out/wide.json" \
    --assets "$EPF_ASSETS" --report-coverage --sequences zurich_city_01_{a,b,c,d,e,f} \
    --ray-attribute-donor "$work/spatial_far_train/step_020000.pt" --save-query-rasters "$out/rasters"
