#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
work="$run/ray_heads_1208"
deps=/data/userwj/projects/epf-deps
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
exec 9>"$run/epf-gpu1.lock"
flock 9

out="$work/layer_swap_validation"
if [[ ! -s "$out/wide.json" ]]; then
    stage=$(mktemp -d "$work/layer_swap_validation.XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$work/supervised_train/step_012000.pt" "$stage/wide.json" \
        --assets "$EPF_ASSETS" --report-coverage --sequences zurich_city_01_{a,b,c,d,e,f} \
        --ray-layer-donor "$work/gray_train/step_012000.pt" --preview "$stage/wide.png" \
        --save-query-rasters "$stage/rasters" --save-alpha-rasters
    mv -T "$stage" "$out"
    trap - EXIT
fi
archive=results/ray_heads_1208/layer_swap
mkdir -p "$archive"
python scripts/audit_ray_layer_validation.py "$out/wide.json" > "$archive/summary.tmp"
cp "$out"/{wide.json,wide.png} "$archive/"
mv "$archive/summary.tmp" "$archive/summary.json"
(cd "$archive"; sha256sum summary.json wide.json wide.png > archive.sha256)
