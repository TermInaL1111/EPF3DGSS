#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/nvs_504_1207/teacher_grid"
geometry="$run/eventscape_realm_20k/geometry/latest.pt"
start="$run/octree_pixel_mixed_12k/latest.pt"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
if [[ ${1:-} == finish ]]; then
    while systemctl --user is-active --quiet epf-1207-rgb-teacher-grid-train.service; do sleep 180; done
    python scripts/audit_nvs_504_teacher_grid.py train > "$work/selection.tmp"
    mv "$work/selection.tmp" "$work/selection.json"
    if ! python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$work/selection.json"; then
        exit 0
    fi
    exec 9>"$run/epf-gpu0.lock"
    flock 9
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$work/holdout" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --head octree_pixel \
        --target-offset 4 --seed 11 --lpips --image-size 504 --init-head "$work/train/step_012000.pt" \
        --reference-sources --target-pixel-centers --steps 0
    python scripts/audit_nvs_504_teacher_grid.py holdout > "$work/holdout_audit.tmp"
    mv "$work/holdout_audit.tmp" "$work/holdout_audit.json"
    exit 0
fi
case "${1:-}" in
    smoke) fit=(--steps 24 --val-limit 4 --save-every 24);;
    train) test -s "$work/smoke_audit.json"; fit=(--steps 12000 --val-limit 144 --save-every 4000);;
    *) exit 2;;
esac
mkdir -p "$work"
exec 9>"$run/epf-gpu0.lock"
flock 9
sha256sum "$geometry" "$start" "$EPF_ASSETS/dvlt.safetensors" > "$work/input.sha256"
python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" "$geometry" "$work/$1" \
    --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
    --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --head octree_pixel \
    --target-offset 4 --seed 11 --lr 1e-4 --lpips --image-size 504 --init-head "$start" \
    --known-source-intrinsics --refit-training-scale --source-view-weight .5 --rgb-teacher-weight .1 \
    --rgb-teacher-image-size 504 --validation-only "${fit[@]}"
