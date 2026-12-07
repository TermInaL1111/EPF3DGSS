#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/nvs_pixel_attributes_1207"
candidate=${1:?pixel, sparse or appearance}
mode=${2:-parallel}
case "$mode" in
    parallel) ;;
    spare-gpu1) [[ "$candidate" == pixel ]];;
    *) exit 2;;
esac
case "$candidate" in
    pixel)
        units=(epf-1207-pixel-attributes-finish.timer epf-1207-pixel-attributes-finish.service)
        validation=validation_audit.json
        control=control
        ;;
    sparse)
        units=(epf-1207-sparse-context.service)
        validation=sparse_validation_audit.json
        control=control
        ;;
    appearance)
        units=(epf-1207-event-appearance.service)
        validation=appearance_validation_audit.json
        control=appearance_control
        ;;
    *) exit 2;;
esac
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"

while systemctl --user is-active --quiet "${units[@]}"; do sleep 180; done
selected=$(python -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["selected"]))' "$work/$validation")
if [[ "$selected" == 0 ]]; then exit 0; fi
replay="$work/${candidate}_raster_replay"

arm() (
    export CUDA_VISIBLE_DEVICES="$1"
    name="$2"
    weight="$work/${name}_train/step_012000.pt"
    head=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["head"])' "$work/${name}_train/config.json")
    folder="$replay/$name"
    lock="$run/epf-gpu$1.lock"
    if [[ "$mode" == spare-gpu1 ]]; then lock="$run/epf-gpu1-pixel-replay.lock"; fi
    exec 9>"$lock"
    flock 9
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "$run/eventscape_realm_20k/geometry/latest.pt" "$folder" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --head "$head" --geometry predicted \
        --known-source-intrinsics --target-offset 4 --image-size 504 --seed 11 --lpips --lr 1e-4 \
        --init-head "$weight" --report-source-depth --steps 0 --save-query-rasters
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$weight" "$folder/thun.json" --assets "$EPF_ASSETS" --sequences thun_00_a \
        --report-source-geometry --preview "$folder/thun.png" --save-query-rasters "$folder/rasters_thun"
)

if [[ "$mode" == spare-gpu1 ]]; then
    arm 1 "$control"
    arm 1 "$candidate"
else
    arm 0 "$control" &
    first=$!
    arm 1 "$candidate" &
    second=$!
    failed=0
    wait "$first" || failed=1
    wait "$second" || failed=1
    if [[ "$failed" == 1 ]]; then exit 1; fi
fi
python scripts/audit_nvs_holdout_rasters.py "$replay" "$work" "$control" "$candidate" > "$replay/audit.tmp"
mv "$replay/audit.tmp" "$replay/audit.json"
