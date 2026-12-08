#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/nvs_pixel_span_1208"
replacement=()
case "${1:-append}" in
    append) ;;
    replace)
        work="$run/nvs_pixel_span_replacement_1208"
        replacement=(--dsec-span-replace)
        ;;
    *) exit 2 ;;
esac
base="$run/nvs_pixel_attributes_1207/pixel_train/step_012000.pt"
manifest="$work/dsec_train.json"
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"

while systemctl --user is-active --quiet epf-1207-event-appearance.service epf-1207-sparse-context.service \
    epf-1207-head-224.timer epf-1207-head-224.service epf-1208-pixel-raster-spare1.service; do
    sleep 180
done
mkdir -p "$work"
gzip -cd results/span_feature_readout/protocol/dsec_train.json.gz > "$manifest"

arm() (
    policy="$1"
    export CUDA_VISIBLE_DEVICES="$2"
    phase="$3"
    folder="$work/${policy}_$phase"
    weight="$base"
    exec 9>"$run/epf-gpu$2.lock"
    flock 9
    case "$phase" in
        smoke) opts=(--steps 24 --val-limit 4 --validation-only --mse-weight 1);;
        replay)
            weight="$work/${policy}_smoke/step_000024.pt"
            opts=(--steps 0 --val-limit 4 --validation-only)
            ;;
        train)
            test -s "$work/smoke_audit.json"
            opts=(--steps 12000 --val-limit 144 --save-every 4000 --validation-only --mse-weight 1)
            ;;
        holdout)
            weight="$work/${policy}_train/step_012000.pt"
            opts=(--steps 0 --save-query-rasters)
            ;;
        *) exit 2;;
    esac
    if [[ "$phase" == smoke || "$phase" == train ]]; then
        opts+=(--dsec-span-training "$manifest" --dsec-span-sources "$policy" "${replacement[@]}")
    fi
    sha256sum "$geometry" "$weight" "$manifest" "$run/dsec_temporal_cameras/"{train,val,test}.json \
        "$run/eventscape_rgbd_cameras/"{train,val,test}.json > "$folder.inputs.sha256"
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$folder" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --known-source-intrinsics \
        --head octree_pixel_visibility_pixel_attributes --target-offset 4 --image-size 504 --seed 11 --lpips \
        --lr 1e-4 --init-head "$weight" --report-source-depth "${opts[@]}"
    if [[ "$phase" == train ]]; then
        python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
            "$deps/fast-feature-fields" "$folder/step_012000.pt" "$folder/wide.json" --assets "$EPF_ASSETS" \
            --report-source-geometry --preview "$folder/wide.png" --sequences zurich_city_01_{a,b,c,d,e,f}
    elif [[ "$phase" == holdout ]]; then
        python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
            "$deps/fast-feature-fields" "$weight" "$folder/thun.json" --assets "$EPF_ASSETS" \
            --report-source-geometry --preview "$folder/thun.png" --sequences thun_00_a \
            --save-query-rasters "$folder/rasters_thun"
    fi
)

pair() {
    local first second failed=0
    arm short 0 "$1" &
    first=$!
    arm varying 1 "$1" &
    second=$!
    wait "$first" || failed=1
    wait "$second" || failed=1
    return "$failed"
}

pair smoke
pair replay
python scripts/audit_nvs_pixel_span.py smoke --work "$work" > "$work/smoke.tmp"
mv "$work/smoke.tmp" "$work/smoke_audit.json"
pair train
python scripts/audit_nvs_pixel_span.py train --work "$work" > "$work/validation.tmp"
mv "$work/validation.tmp" "$work/validation_audit.json"
if python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$work/validation_audit.json"; then
    pair holdout
fi
