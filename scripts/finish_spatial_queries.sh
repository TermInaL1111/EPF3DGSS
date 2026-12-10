#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
work="$run/ray_spatial_queries_1210"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
for policy in near far; do
    unit="epf-spatial-query-$policy"
    while systemctl --user is-active --quiet "$unit"; do sleep 30; done
    test -s "$work/spatial_${policy}_train/wide.json"
    sha256sum --status -c "$work/spatial_$policy.inputs.sha256"
done
archive="$PWD/results/ray_spatial_queries_1210"
if [[ -d "$archive" ]]; then
    (cd "$archive" && sha256sum --status -c archive.sha256)
    exit
fi
stage=$(mktemp -d "$PWD/results/.spatial_queries.XXXXXXXX")
python scripts/audit_ray_validation_tone.py "$run" "$stage/validation.json" --spatial-queries
if python -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["passed"] else 1)' "$stage/validation.json"; then
    source scripts/ray_holdout_common.sh
    if [[ ! -s "$work/spatial_far_holdout/thun.json" ]]; then holdout spatial_far 1; fi
    CUDA_VISIBLE_DEVICES= python scripts/audit_nvs_holdout_rasters.py "$work" "$work" spatial_control spatial_far \
        --control-work "$run/ray_research_504_1209" --in-place --cpu-perceptual > "$stage/holdout.json"
fi
python - "$work" "$stage" <<'PY'
from pathlib import Path
import json
import shutil
import sys

from archive_nvs_504 import copy_run
from audit_ray_research_504 import digest

work, stage = map(Path, sys.argv[1:])
for arm in ('spatial_near','spatial_far'):
    for phase in ('smoke','reload','train'):
        copy_run(stage, f'{arm}_{phase}', work)
    folder = work / f'{arm}_train'
    weights = folder / 'step_020000.pt'
    checksum = digest(weights)
    assert json.loads((folder/'wide.json').read_bytes())['weights_sha256'] == checksum
    (stage/f'{arm}_train/weight.sha256').write_text(f'{checksum}  {weights}\n')
    shutil.copyfile(work/f'{arm}.inputs.sha256', stage/f'{arm}.inputs.sha256')
if (stage/'holdout.json').exists():
    copy_run(stage, 'spatial_far_holdout', work)
PY
(cd "$stage" && find . -type f ! -name archive.sha256 -print0 | sort -z | xargs -0 sha256sum > archive.sha256 && sha256sum --status -c archive.sha256)
mv -T "$stage" "$archive"
