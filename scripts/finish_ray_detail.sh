#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
work="$run/ray_heads_1208"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"

bash scripts/run_ray_heads.sh detail 504
archive=results/ray_heads_1208/detail
mkdir -p "$archive"
python scripts/audit_ray_detail.py > "$archive/validation.tmp"
mv "$archive/validation.tmp" "$archive/validation.json"
cp "$work/detail.inputs.sha256" "$archive/"
selected=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$archive/validation.json")
if [[ "$selected" == True ]]; then
    source scripts/ray_holdout_common.sh
    holdout detail 1
    python scripts/audit_nvs_holdout_rasters.py "$work" "$work" supervised detail --in-place \
        > "$archive/holdout.json"
fi
python - "$work" "$archive" "$selected" <<'ARCHIVE'
from pathlib import Path
import sys

from archive_nvs_504 import copy_run

work, archive = map(Path, sys.argv[1:3])
phases = ['smoke', 'reload', 'train']
if sys.argv[3] == 'True':
    phases.append('holdout')
for phase in phases:
    copy_run(archive, f'detail_{phase}', work)
ARCHIVE
(cd "$archive"; find . -type f ! -name archive.sha256 -print0 | sort -z | xargs -0 sha256sum > archive.sha256)
