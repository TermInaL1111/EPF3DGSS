#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/nvs_504_1207"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
case "${1:-}" in
    224) gpu=0; weights="$run/visibility_fusion/visibility/step_012000.pt";;
    504) gpu=1; weights="$work/visibility_train/step_012000.pt";;
    *) exit 2;;
esac
export CUDA_VISIBLE_DEVICES=$gpu
lock="$run/epf-gpu$gpu.lock"
controls=(--geometry-controls --report-source-geometry --photometric-oracle)
case "${2:-}" in
    smoke) cohort=(--sequences zurich_city_01_a --per-sequence 1);;
    validation) cohort=(--sequences zurich_city_01_{a,b,c,d,e,f});;
    20ms|100ms)
        cohort=(--sequences zurich_city_01_{a,b,c,d,e,f})
        duration=${2%ms}
        controls=(--event-window-us "$((duration * 1000))" --report-source-geometry --photometric-oracle)
        lock="$run/epf-gpu$gpu-trace.lock"
        ;;
    *) exit 2;;
esac
mkdir -p "$work/wide_controls"
out="$work/wide_controls/${1}_${2}"
exec 9>"$lock"
flock 9
python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
    "$deps/fast-feature-fields" "$weights" "$out.json" --assets "$EPF_ASSETS" --preview "$out.png" \
    "${controls[@]}" "${cohort[@]}"
