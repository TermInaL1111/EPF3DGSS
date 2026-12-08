#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/ray_heads_1208"
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
for arm in surface plane; do
    while systemctl --user is-active --quiet "epf-1208-rays-$arm-full.service"; do sleep 600; done
    test -s "$work/${arm}_train/wide.json"
done
python scripts/audit_ray_heads.py --layers > "$work/layers.tmp"
mv "$work/layers.tmp" "$work/layers.json"
selected=$(python - "$work/layers.json" <<'PY'
import json,sys
report = json.load(open(sys.argv[1]))
print(' '.join(a for a in ('surface','plane') if report[a]['selected']))
PY
)
cat "$work/layers.json"
if [[ -z "$selected" ]]; then exit 0; fi
holdout() (
    arm="$1"
    export CUDA_VISIBLE_DEVICES="$2"
    exec 9>"$run/epf-gpu$2.lock"
    flock 9
    weight="$work/${arm}_train/step_012000.pt"
    folder="$work/${arm}_holdout"
    sha256sum --status -c "$work/$arm.inputs.sha256"
    head=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["head"])' "$work/${arm}_train/config.json")
    python -u train_dsec_gaussians.py "$EPF_DSEC" "$EPF_ASSETS" "$deps/fast-feature-fields" \
        "$run/eventscape_realm_20k/geometry/latest.pt" "$folder" \
        --eventscape-root /data/userwj/datasets/EventScape --eventscape-cameras "$run/eventscape_rgbd_cameras" \
        --dsec-temporal-cameras "$run/dsec_temporal_cameras" --geometry predicted --known-source-intrinsics \
        --head "$head" --target-offset 4 --image-size 504 --seed 11 --lpips --init-head "$weight" \
        --report-source-depth --steps 0 --save-query-rasters
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$weight" "$folder/thun.json" --assets "$EPF_ASSETS" \
        --report-source-geometry --report-coverage --preview "$folder/thun.png" --sequences thun_00_a \
        --save-query-rasters "$folder/rasters_thun"
)
holdout control 0 &
pid=$!
for arm in $selected; do holdout "$arm" 1; done
wait "$pid"
for arm in $selected; do
    python scripts/audit_nvs_holdout_rasters.py "$work" "$work" control "$arm" --in-place > "$work/$arm.holdout.tmp"
    mv "$work/$arm.holdout.tmp" "$work/$arm.holdout.json"
done
