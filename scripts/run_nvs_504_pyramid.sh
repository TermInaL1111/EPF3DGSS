#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
work="$run/nvs_504_1207/pyramid"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
case "${1:-}" in
    fixed) gpu=0; pyramid=(--fixed-gs-pyramid);;
    dynamic) gpu=1; pyramid=();;
    *) exit 2;;
esac
export CUDA_VISIBLE_DEVICES=$gpu
case "${2:-}" in
    smoke) extra=(--steps 24 --val-limit 4 --save-every 24);;
    replay) extra=(--steps 0 --val-limit 4 --init-head "$work/${1}_smoke/step_000024.pt"); pyramid=();;
    train) test -s "$work/smoke_audit.json"; extra=(--steps 12000 --val-limit 144 --save-every 4000);;
    holdout)
        test -s "$work/validation_audit.json"
        extra=(--steps 0 --init-head "$work/${1}_train/step_012000.pt")
        pyramid=()
        ;;
    *) exit 2;;
esac
mkdir -p "$work"
unit=epf-1207-exposure-short-train.service
rgb_unit=epf-1207-rgb-224.service
if [[ $gpu == 1 ]]; then
    unit=epf-1207-exposure-varying-train.service
    rgb_unit=epf-1207-rgb-504.service
fi
lock="$run/epf-gpu$gpu.lock"
if systemctl --user is-active --quiet "$unit" || {
    [[ $2 == holdout ]] && systemctl --user is-active --quiet "$rgb_unit"
}; then
    lock="$run/epf-gpu$gpu-pyramid.lock"
fi
exec 9>"$lock"
flock 9
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
dest="$work/${1}_${2}"
sha256sum "$geometry" > "$dest.inputs.sha256"
evaluation=(--validation-only)
if [[ $2 == holdout ]]; then evaluation=(); fi
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$dest" \
    --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
    --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --head octree_pixel_visibility_only \
    --known-source-intrinsics --target-offset 4 --seed 11 --lr 1e-4 --lpips --image-size 504 \
    "${evaluation[@]}" "${pyramid[@]}" "${extra[@]}"
if [[ $2 == train || $2 == holdout ]]; then
    checkpoint="$work/${1}_train/step_012000.pt"
    sequences=(zurich_city_01_{a,b,c,d,e,f})
    if [[ $2 == holdout ]]; then sequences=(thun_00_a); fi
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$checkpoint" "$dest/wide.json" --assets "$EPF_ASSETS" \
        --report-source-geometry --preview "$dest/wide.png" --sequences "${sequences[@]}"
fi
