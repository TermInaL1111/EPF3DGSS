#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm=${1:?gray or supervised}
case "$arm" in
    gray) gpu=0; head=ray_gray ;;
    supervised) gpu=1; head=ray_joint ;;
    *) exit 2 ;;
esac
limit=${2:-144}
case "$limit" in 4|144) ;; *) exit 2 ;; esac

run=/data/userwj/epf-runs
work="$run/ray_heads_1208"
deps=/data/userwj/projects/epf-deps
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
exec 9>"$run/epf-gpu$gpu.lock"
flock 9

sha256sum --status -c "$work/$arm.inputs.sha256"
for pose in predicted reference; do
    if [[ "$pose" == predicted ]]; then
        camera=--known-source-intrinsics
    else
        camera=--reference-sources
    fi
    output="$work/attribute_validation/$arm/$pose"
    if [[ "$limit" == 4 ]]; then output="$work/attribute_smoke/$arm/$pose"; fi
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "$run/eventscape_realm_20k/geometry/latest.pt" "$output" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --head "$head" \
        "$camera" --target-offset 4 --image-size 504 --seed 11 --lpips \
        --init-head "$work/${arm}_train/step_012000.pt" --steps 0 --validation-only --val-limit "$limit" \
        --report-source-depth --report-source-raster --ray-view-controls --save-query-rasters
done

if [[ "$limit" == 144 ]]; then
    folder="$work/attribute_validation/$arm"
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$work/${arm}_train/step_012000.pt" "$folder/wide.json" \
        --assets "$EPF_ASSETS" --report-source-geometry --report-coverage \
        --sequences zurich_city_01_{a,b,c,d,e,f} --preview "$folder/wide.png" \
        --save-query-rasters "$folder/wide_rasters" --save-alpha-rasters
fi
