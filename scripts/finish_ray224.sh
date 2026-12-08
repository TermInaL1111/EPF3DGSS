#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
work="$run/ray_heads_224_1209"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
for name in control plane gray supervised-pair; do
    while systemctl --user is-active --quiet "epf-ray224-$name.service"; do sleep 600; done
    test -s "$work/${name%-pair}_train/wide.json"
done
python scripts/audit_ray_resolution.py > "$work/validation.tmp"
mv "$work/validation.tmp" "$work/validation.json"
selected=$(python -c 'import json,sys; print(" ".join(k for k,v in json.load(open(sys.argv[1])).items() if v["selected224"]))' "$work/validation.json")
[[ -n "$selected" ]] || exit 0
source scripts/ray_holdout_common.sh
export RAY_IMAGE_SIZE=224
# Include the frozen comparator for each selected mechanism.
for arm in $(printf '%s\n' control plane $selected | awk '!seen[$0]++'); do
    holdout "$arm" 0
done
for arm in $selected; do
    ref=plane
    if [[ "$arm" == plane ]]; then ref=control; fi
    python scripts/audit_nvs_holdout_rasters.py "$work" "$work" "$ref" "$arm" --in-place > "$work/$arm.holdout.json"
done
