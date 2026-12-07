#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/nvs_pixel_attributes_1207"
base="$run/nvs_504_1207/visibility_train/step_012000.pt"
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"

fit() {
    local phase="$1" init="$2"
    shift 2
    local dest="$work/sparse_$phase"
    sha256sum "$geometry" "$init" "$run/dsec_temporal_cameras/"{train,val,test}.json \
        "$run/eventscape_rgbd_cameras/"{train,val,test}.json > "$dest.inputs.sha256"
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$dest" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --head octree_pixel_visibility_sparse_context \
        --geometry predicted --known-source-intrinsics --target-offset 4 --image-size 504 --seed 11 --lpips \
        --lr 1e-4 --init-head "$init" --report-source-depth "$@"
}

audit() {
    local phase="$1" dest="$2"
    python scripts/audit_nvs_pixel_attributes.py "$phase" --candidate sparse > "$work/$dest.tmp"
    mv "$work/$dest.tmp" "$work/$dest.json"
}

if [[ ${1:-} == queued ]]; then
    while systemctl --user is-active --quiet epf-1207-scale-spanfit-short-train.service \
        epf-1207-scale-spanfit-finish.timer epf-1207-scale-spanfit-finish.service; do
        sleep 180
    done
fi

(
    # Leave the main lock free for the already scheduled paired readouts.
    exec 9>"$run/epf-gpu0-sparse-context.lock"
    flock 9
    fit smoke "$base" --steps 24 --val-limit 4 --save-every 24 --validation-only --mse-weight 1
    fit replay "$work/sparse_smoke/step_000024.pt" --steps 0 --val-limit 4 --validation-only
    audit smoke sparse_smoke_audit
    fit train "$base" --steps 12000 --val-limit 144 --save-every 4000 --validation-only --mse-weight 1
)

while systemctl --user is-active --quiet epf-1207-pixel-attributes-finish.timer \
    epf-1207-pixel-attributes-finish.service; do
    sleep 180
done
(
    exec 9>"$run/epf-gpu0.lock"
    flock 9
    folder="$work/sparse_train"
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$folder/step_012000.pt" "$folder/wide.json" --assets "$EPF_ASSETS" \
        --report-source-geometry --preview "$folder/wide.png" --sequences zurich_city_01_{a,b,c,d,e,f}
)
audit train sparse_validation_audit
if ! python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$work/sparse_validation_audit.json"; then
    exit 0
fi
if [[ ! -s "$work/control_holdout/val_test_dsec.json" || ! -s "$work/control_holdout/val_test_eventscape.json" ]]; then
    bash scripts/run_nvs_pixel_attributes.sh control holdout
fi
(
    exec 9>"$run/epf-gpu0.lock"
    flock 9
    fit holdout "$work/sparse_train/step_012000.pt" --steps 0
)
audit holdout sparse_holdout_audit
