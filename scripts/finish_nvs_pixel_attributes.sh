#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
work="$run/nvs_pixel_attributes_1207"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
units=(epf-1207-pixel-attributes-control-train.service epf-1207-pixel-attributes-pixel-train.service)
while systemctl --user is-active --quiet "${units[@]}"; do sleep 180; done
wide() (
    export CUDA_VISIBLE_DEVICES="$1"
    exec 9>"$run/epf-gpu$1.lock"
    flock 9
    folder="$work/${2}_train"
    python -u evaluate_dsec_wide_nvs.py epf "$EPF_DSEC" "$run/dsec_wide_nvs/cameras.json" \
        "$deps/fast-feature-fields" "$folder/step_012000.pt" "$folder/wide.json" --assets "$EPF_ASSETS" \
        --report-source-geometry --preview "$folder/wide.png" --sequences zurich_city_01_{a,b,c,d,e,f}
)
wide 0 control &
first=$!
wide 1 pixel &
second=$!
wait "$first"
wait "$second"
python scripts/audit_nvs_pixel_attributes.py train > "$work/validation.tmp"
mv "$work/validation.tmp" "$work/validation_audit.json"
if ! python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$work/validation_audit.json"; then
    exit 0
fi
bash scripts/run_nvs_pixel_attributes.sh control holdout &
first=$!
bash scripts/run_nvs_pixel_attributes.sh pixel holdout &
second=$!
wait "$first"
wait "$second"
python scripts/audit_nvs_pixel_attributes.py holdout > "$work/holdout.tmp"
mv "$work/holdout.tmp" "$work/holdout_audit.json"
