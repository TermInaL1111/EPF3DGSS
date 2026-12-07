#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/nvs_504_1207"
case "${1:-}" in
    0) exposure=short; pyramid=fixed;;
    1) exposure=varying; pyramid=dynamic;;
    *) exit 2;;
esac
export CUDA_VISIBLE_DEVICES="$1"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
exec 9>"$run/epf-gpu$1-pyramid.lock"
flock 9
for dest in "$work/span_exposure/${exposure}_train" "$work/pyramid/${pyramid}_train"; do
    if [[ -s "$dest/wide.json" ]]; then continue; fi
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$dest/step_012000.pt" "$dest/wide.json" --assets "$EPF_ASSETS" \
        --report-source-geometry --preview "$dest/wide.png" --sequences zurich_city_01_{a,b,c,d,e,f}
done
