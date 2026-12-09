#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
work="$run/ray_heads_1208"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"

bash scripts/run_ray_heads.sh single_budget 504
archive=results/ray_heads_1208/equal_budget
python scripts/audit_ray_heads.py --equal-budget --archive "$archive" > "$work/equal_budget.json"
if python - "$work/equal_budget.json" <<'GATE'
import json, sys
from pathlib import Path

sys.exit(not json.loads(Path(sys.argv[1]).read_text())['single_budget']['selected'])
GATE
then
    source scripts/ray_holdout_common.sh
    holdout single_budget 0
    python scripts/audit_nvs_holdout_rasters.py "$work" "$work" plane single_budget --in-place \
        > "$work/single_budget.holdout.json"
    python - "$work" "$archive" <<'ARCHIVE'
from pathlib import Path
import shutil
import sys

from archive_nvs_504 import copy_run

work, archive = map(Path, sys.argv[1:])
copy_run(archive, 'single_budget_holdout', work)
shutil.copyfile(work / 'single_budget.holdout.json', archive / 'holdout.json')
ARCHIVE
fi
(cd "$archive"; find . -type f ! -name archive.sha256 -print0 | sort -z | xargs -0 sha256sum > archive.sha256)
