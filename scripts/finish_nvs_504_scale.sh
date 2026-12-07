#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/nvs_504_1207/scale"
units=(epf-1207-scale-depth-train.service epf-1207-scale-joint-train.service)
audit_args=()
if [[ ${1:-} == span ]]; then
    work="$run/nvs_504_1207/scale_span_training"
    units=(epf-1207-scale-spanfit-short-train.service epf-1207-scale-spanfit-varying-train.service)
    audit_args=(--vary-span)
fi
while systemctl --user is-active --quiet "${units[@]}"; do
    sleep 180
done
python scripts/audit_nvs_504_scale.py train "${audit_args[@]}" > "$work/selection.tmp"
mv "$work/selection.tmp" "$work/selection.json"
selected=$(python - "$work/selection.json" <<'PY'
import json,sys
arms=json.load(open(sys.argv[1]))['arms']
winner=max((arm for arm,record in arms.items() if record['eligible']),
           key=lambda arm:arms[arm]['wide']['all']['delta_psnr_db']['epf_predicted'],default='')
print(winner)
PY
)
if [[ -z "$selected" ]]; then exit 0; fi
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
exec 9>"$run/epf-gpu0.lock"
flock 9
for arm in original "$selected"; do
    out="$work/${arm}_holdout"
    weight="$run/nvs_504_1207/visibility_train/step_012000.pt"
    if [[ "$arm" != original ]]; then weight="$work/${arm}_train/step_012000.pt"; fi
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "$run/eventscape_realm_20k/geometry/latest.pt" "$out" --eventscape-root /data/userwj/datasets/EventScape \
        --eventscape-cameras "$run/eventscape_rgbd_cameras" --dsec-temporal-cameras "$run/dsec_temporal_cameras" \
        --geometry predicted --head octree_pixel_visibility_only --target-offset 4 --lpips --image-size 504 \
        --known-source-intrinsics --report-source-depth --steps 0 --init-head "$weight"
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$weight" "$out/wide.json" --assets "$EPF_ASSETS" \
        --report-source-geometry --preview "$out/wide.png" --sequences thun_00_a
done
