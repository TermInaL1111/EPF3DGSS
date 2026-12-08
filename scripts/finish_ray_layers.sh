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
source scripts/ray_holdout_common.sh
holdout control 0 &
pid=$!
for arm in $selected; do holdout "$arm" 1; done
wait "$pid"
for arm in $selected; do
    python scripts/audit_nvs_holdout_rasters.py "$work" "$work" control "$arm" --in-place > "$work/$arm.holdout.tmp"
    mv "$work/$arm.holdout.tmp" "$work/$arm.holdout.json"
done
