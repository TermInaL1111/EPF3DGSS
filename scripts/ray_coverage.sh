#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
case "$1" in
    0) arms=(control heatmap) ;;
    1) arms=(frequency) ;;
    *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="$1"
exec 9>"$run/epf-gpu$1.lock"
flock 9
for arm in "${arms[@]}"; do
    work="$run/ray_heads_1208"
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$work/${arm}_train/step_012000.pt" "$work/$arm.coverage.json" \
        --assets "$EPF_ASSETS" --report-coverage --sequences zurich_city_01_{a,b,c,d,e,f}
done
