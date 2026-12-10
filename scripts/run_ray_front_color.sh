#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
arm=${1:?control, color_edge, spatial_near or spatial_far}
run=/data/userwj/epf-runs
root="$run/ray_front_color_1210"
endpoint=()
wide_options=()
loss=(--mse-weight 1 --source-raster-weight .5 --ray-alpha-weight .02 --lpips-weight .1)
case "$arm" in
    control) gpu=0 ;;
    color_edge) gpu=1; loss+=(--front-color-weight .25 --gradient-weight .5) ;;
    spatial_near|spatial_far)
        if [[ "$arm" == spatial_far ]]; then gpu=1; else gpu=0; fi
        root="$run/ray_spatial_queries_1210"
        manifest="$run/ray_research_504_1209/query_pairs.json"
        loss+=(--dsec-span-training "$manifest" --dsec-span-replace --dsec-span-sources varying
               --dsec-span-queries "${arm#spatial_}")
        endpoint=(--save-query-rasters)
        wide_options=(--save-query-rasters "$root/${arm}_train/rasters_wide")
        ;;
    *) exit 2 ;;
esac
parent="$run/ray_research_504_1209/spatial_control_train/step_012000.pt"
deps=/data/userwj/projects/epf-deps
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
mkdir -p "$root"
exec 9>"$run/epf-gpu$gpu.lock"
flock 9
sha256sum "$parent" "$geometry" "$run/dsec_temporal_cameras/"{train,val}.json "$run/eventscape_rgbd_cameras/"{train,val}.json > "$root/$arm.inputs.sha256"
if [[ -n "${manifest:-}" ]]; then
    sha256sum "$manifest" >> "$root/$arm.inputs.sha256"
fi
fit() {
    local phase=$1 weights=$2
    shift 2
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$root/${arm}_$phase" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --known-source-intrinsics \
        --head ray_joint_feedback_spatial --init-head "$weights" --target-offset 4 --image-size 504 --seed 11 --lpips \
        --lr .0001 --validation-only --report-source-depth "$@"
}
fit smoke "$parent" --steps 24 --val-limit 4 "${loss[@]}"
fit reload "$root/${arm}_smoke/step_000024.pt" --steps 0 --val-limit 4
python scripts/audit_ray_research_504.py reload "$root" "$arm"
fit train "$parent" --steps 20000 --save-every 4000 --val-limit 144 "${loss[@]}" "${endpoint[@]}"
python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
    "$deps/fast-feature-fields" "$root/${arm}_train/step_020000.pt" "$root/${arm}_train/wide.json" --assets "$EPF_ASSETS" \
    --report-source-geometry --report-coverage --preview "$root/${arm}_train/wide.png" --sequences zurich_city_01_{a,b,c,d,e,f} "${wide_options[@]}"
