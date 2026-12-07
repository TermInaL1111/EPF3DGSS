#!/usr/bin/env bash
# Replay the original source-view and RGB-feature losses at either geometry resolution.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
work="$run/nvs_504_1207/rgb_objective"
deps=/data/userwj/projects/epf-deps
width=${1:?224 or 504}
case "$width" in 224) gpu=0;; 504) gpu=1;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES=$gpu
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
mkdir -p "$work"
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
init="$run/octree_pixel_mixed_12k/latest.pt"
common=(--eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras"
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --head octree_pixel
        --target-offset 4 --seed 11 --lr 1e-4 --lpips --image-size "$width")
objective=(--known-source-intrinsics --refit-training-scale --source-view-weight .5 --rgb-teacher-weight .1)
trainer=(python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry")
phase=${2:?fit or holdout}
if [[ "$phase" == fit ]]; then
    exposure_arm=short
    if [[ "$gpu" == 1 ]]; then exposure_arm=varying; fi
    while systemctl --user is-active --quiet "epf-1207-exposure-$exposure_arm-train.service"             epf-1207-exposure-select.service ||           [[ $(systemctl --user show -p SubState --value epf-1207-exposure-select.timer) == waiting ]]; do
        sleep 180
    done
fi
exec 9>"$run/epf-gpu$gpu.lock"
flock 9
case "$phase" in
    fit)
        sha256sum "$geometry" "$init" "$EPF_ASSETS/dvlt.safetensors" > "$work/$width.inputs.sha256"
        smoke="$work/${width}_smoke"
        "${trainer[@]}" "$smoke" "${common[@]}" "${objective[@]}" \
            --init-head "$init" --steps 24 --validation-only --val-limit 4 --save-every 24
        python scripts/audit_nvs_504_rgb_objective.py smoke --width "$width"
        "${trainer[@]}" "$work/${width}_train" "${common[@]}" "${objective[@]}" \
            --init-head "$init" --steps 12000 --validation-only --val-limit 144 --save-every 4000
        ;;
    holdout)
        test -s "$work/validation.json"
        final="$work/${width}_train/step_012000.pt"
        "${trainer[@]}" "$work/${width}_holdout" "${common[@]}" --reference-sources --target-pixel-centers \
            --steps 0 --init-head "$final"
        ;;
    *) exit 2;;
esac
