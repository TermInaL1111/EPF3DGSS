#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
case "${1:?parent or far}" in
    parent) weights="$run/ray_research_504_1209/spatial_control_train/step_012000.pt"; gpu=0 ;;
    far) weights="$run/ray_spatial_queries_1210/spatial_far_train/step_020000.pt"; gpu=1 ;;
    *) exit 2 ;;
esac
out="$run/ray_spatial_queries_1210/coverage/$1"
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
exec 9>"$run/epf-gpu$gpu.lock"
flock 9
mkdir -p "$out"
python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
    "$deps/fast-feature-fields" "$weights" "$out/wide.json" --assets "$EPF_ASSETS" \
    --report-source-geometry --report-coverage --sequences zurich_city_01_{a,b,c,d,e,f} \
    --save-query-rasters "$out/rasters" --save-alpha-rasters
