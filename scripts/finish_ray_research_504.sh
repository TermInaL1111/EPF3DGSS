#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
study=${1:?queries or feedback}
unit=${2:?corresponding training unit}
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/ray_research_504_1209"
archive="$PWD/results/ray_research_504_1209/$study"
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
case "$study" in
    queries) gpu=0; arms=(predicted_near predicted_far reference_near reference_far) ;;
    feedback) gpu=1; arms=(feedback spatial_control) ;;
    *) exit 2 ;;
esac
while [[ ! -s "$work/$study.json" ]]; do
    if ! systemctl --user is-active --quiet "$unit"; then
        [[ -s "$work/$study.json" ]] && break
        systemctl --user status --no-pager "$unit" || true
        exit 1
    fi
    sleep 30
done
sha256sum --status -c "$work/$study.inputs.sha256"
mkdir -p "$archive"
install -m 644 "$work/$study.json" "$archive/validation.json"
install -m 644 "$work/$study.inputs.sha256" "$archive/inputs.sha256"
selected=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"] or "")' "$work/$study.json")
if [[ -n "$selected" ]]; then
    cp "$work/$study.inputs.sha256" "$work/$selected.inputs.sha256"
    source scripts/ray_holdout_common.sh
    holdout "$selected" "$gpu"
    CUDA_VISIBLE_DEVICES= python scripts/audit_nvs_holdout_rasters.py "$work" "$work" supervised "$selected" \
        --control-work "$run/ray_heads_1208" --in-place --cpu-perceptual > "$archive/holdout.tmp"
    mv "$archive/holdout.tmp" "$archive/holdout.json"
    arms+=("$selected:holdout")
fi
python - "$work" "$archive" "${arms[@]}" <<'PY'
from pathlib import Path
import sys

from archive_nvs_504 import copy_run

root, output = map(Path, sys.argv[1:3])
for entry in sys.argv[3:]:
    arm, separator, phase = entry.partition(':')
    for name in ((phase,) if separator else ('smoke', 'reload', 'train')):
        folder = f'{arm}_{name}'
        if not (output / folder).exists():
            copy_run(output, folder, root)
PY
(
    cd "$archive"
    find . -type f ! -name archive.sha256 -print0 | sort -z | xargs -0 sha256sum > archive.sha256
)
