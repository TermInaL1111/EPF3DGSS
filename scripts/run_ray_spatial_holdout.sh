#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh

run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/ray_research_504_1209"
root="$PWD/results/ray_research_504_1209"
archive="$root/spatial_control"
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"

(cd "$root/feedback"; sha256sum --status -c archive.sha256)
sha256sum --status -c "$work/feedback.inputs.sha256"
if [[ -s "$archive/archive.sha256" ]]; then
    (cd "$archive"; sha256sum --status -c archive.sha256)
    exit
fi
stage=$(mktemp -d "$root/.spatial_control.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
python - "$root/feedback/validation.json" "$work" "$stage/validation.json" <<'PY'
import json
from pathlib import Path
import sys

from audit_ray_research_504 import digest, read

reference, work, output = map(Path, sys.argv[1:])
study = read(reference)
arm = 'spatial_control'
scores = study['arms'][arm]
baseline = study['arms']['supervised']
domains = {'dsec': 'matched_psnr', 'eventscape': 'matched_psnr', 'wide': 'psnr', 'extrapolation': 'psnr'}
changes = {name: scores[name][metric] - baseline[name][metric] for name, metric in domains.items()}
assert study['deltas_from_supervised_db'][arm] == changes
assert scores['weight_sha256'] == digest(work / 'spatial_control_train/step_012000.pt')
assert baseline['weight_sha256'] == digest(work.parent / 'ray_heads_1208/supervised_train/step_012000.pt')
assert study['camera_manifest_sha256'] == digest(work.parent / 'dsec_wide_nvs/cameras.json')
assert min(changes.values()) >= -.02 and max(changes[k] for k in ('dsec', 'eventscape', 'wide')) >= .05
report = dict(selected=arm, arms={arm: scores, 'supervised': baseline},
              camera_manifest_sha256=study['camera_manifest_sha256'], feedback_validation_sha256=digest(reference),
              deltas_from_supervised_db=changes,
              rule=dict(min_each_group_delta_db=-.02, min_gain_in_any_short_or_wide_group_db=.05),
              scope='separate evaluation of the spatial control selected on fixed validation')
output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
PY

cp "$work/feedback.inputs.sha256" "$work/spatial_control.inputs.sha256"
install -m 644 "$work/spatial_control.inputs.sha256" "$stage/inputs.sha256"
source scripts/ray_holdout_common.sh
holdout spatial_control 1
CUDA_VISIBLE_DEVICES= python scripts/audit_nvs_holdout_rasters.py "$work" "$work" supervised spatial_control \
    --control-work "$run/ray_heads_1208" --in-place --cpu-perceptual > "$stage/holdout.json"
python - "$work" "$stage" <<'PY'
from pathlib import Path
import sys

from archive_nvs_504 import copy_run

work, stage = map(Path, sys.argv[1:])
copy_run(stage, 'spatial_control_holdout', work)
PY
(cd "$stage"; find . -type f ! -name archive.sha256 -print0 | sort -z | xargs -0 sha256sum > archive.sha256)
mv -T "$stage" "$archive"
trap - EXIT
