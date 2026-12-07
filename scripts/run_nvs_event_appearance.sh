#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/nvs_pixel_attributes_1207"
base="$run/nvs_504_1207/visibility_train/step_012000.pt"
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"

arm() (
    export CUDA_VISIBLE_DEVICES="$1"
    phase="$2"
    head=octree_pixel_visibility_only
    name=appearance_control
    if [[ "$1" == 1 ]]; then
        head=octree_pixel_visibility_event_appearance
        name=appearance
    fi
    folder="$work/${name}_$phase"
    exec 9>"$run/epf-gpu$1.lock"
    flock 9
    case "$phase" in
        smoke)
            init="$base"
            opts=(--steps 24 --val-limit 4 --save-every 24 --validation-only --mse-weight 1 --source-raster-weight .5)
            ;;
        replay)
            init="$work/${name}_smoke/step_000024.pt"
            opts=(--steps 0 --val-limit 4 --validation-only --report-source-raster)
            ;;
        train)
            test -s "$work/appearance_smoke_audit.json"
            init="$base"
            opts=(--steps 12000 --val-limit 144 --save-every 4000 --validation-only --mse-weight 1 --source-raster-weight .5)
            ;;
        wide)
            folder="$work/${name}_train"
            python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
                "$deps/fast-feature-fields" "$folder/step_012000.pt" "$folder/wide.json" --assets "$EPF_ASSETS" \
                --report-source-geometry --preview "$folder/wide.png" --sequences zurich_city_01_{a,b,c,d,e,f}
            exit
            ;;
        holdout)
            init="$work/${name}_train/step_012000.pt"
            opts=(--steps 0)
            ;;
        *) exit 2;;
    esac
    sha256sum "$geometry" "$init" "$run/dsec_temporal_cameras/"{train,val,test}.json \
        "$run/eventscape_rgbd_cameras/"{train,val,test}.json > "$folder.inputs.sha256"
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$folder" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --head "$head" --geometry predicted \
        --known-source-intrinsics --target-offset 4 --image-size 504 --seed 11 --lpips --lr 1e-4 \
        --init-head "$init" --report-source-depth "${opts[@]}"
)

pair() {
    local first second failed=0
    arm 0 "$1" &
    first=$!
    arm 1 "$1" &
    second=$!
    wait "$first" || failed=1
    wait "$second" || failed=1
    return "$failed"
}

audit() {
    python scripts/audit_nvs_pixel_attributes.py "$1" --candidate appearance > "$work/appearance_$2.tmp"
    mv "$work/appearance_$2.tmp" "$work/appearance_$2.json"
}

while systemctl --user is-active --quiet epf-1207-pixel-attributes-control-train.service \
    epf-1207-pixel-attributes-pixel-train.service epf-1207-pixel-attributes-finish.timer \
    epf-1207-pixel-attributes-finish.service; do
    sleep 180
done
pair smoke
pair replay
audit smoke smoke_audit
pair train
pair wide
audit train validation_audit
if python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$work/appearance_validation_audit.json"; then
    pair holdout
    audit holdout holdout_audit
fi
python scripts/archive_nvs_head_study.py appearance results/nvs_pixel_attributes_1207/appearance_final
