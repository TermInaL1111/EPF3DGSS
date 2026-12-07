#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
root="$run/nvs_504_1207"
case "${1:-}" in
    original) gpu=0; checkpoint="$root/visibility_train/step_012000.pt";;
    depth) gpu=1; checkpoint="$root/scale/depth_train/step_012000.pt";;
    joint) gpu=1; checkpoint="$root/scale/joint_train/step_012000.pt";;
    *) exit 2;;
esac
export CUDA_VISIBLE_DEVICES=$gpu
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
offsets=(2 12 24)
case "${2:-}" in
    smoke) scope=(--sequences zurich_city_01_a --per-sequence 1);;
    validation) scope=(--sequences zurich_city_01_{a,b,c,d,e,f});;
    near) scope=(--sequences zurich_city_01_{a,b,c,d,e,f} --target-offsets 4); offsets=(2);;
    *) exit 2;;
esac
dest="$root/scale_span/$2/$1"
mkdir -p "$dest"
exec 9>"$run/epf-gpu$gpu.lock"
flock 9
for offset in "${offsets[@]}"; do
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$checkpoint" "$dest/$offset.json" --assets "$EPF_ASSETS" \
        --report-source-geometry --preview "$dest/$offset.png" --second-source-offset "$offset" "${scope[@]}"
done
