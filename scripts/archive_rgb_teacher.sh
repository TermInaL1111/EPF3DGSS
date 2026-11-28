#!/usr/bin/env bash
# Collect the completed RGB appearance experiment and verify its numerical replay.
set -euo pipefail
cd "$(dirname "$0")/.."
run="${1:-/data/userwj/epf-runs/source_view_supervision}"
archive=results/source_view_supervision
arm=rgb_teacher_12000
comparison=rgb_teacher_comparison.json
figure=rgb_teacher_comparison.png
stage=$(mktemp -d)
trap 'rm -r "$stage"' EXIT
mkdir "$stage/$arm"
cp "$run/$arm/"{config.json,train.jsonl,val_000000.json,val_004034.json,val_008068.json,val_012000.json,val_test_dsec.json,val_test_eventscape.json,mvsec.json} "$stage/$arm/"
cp "$run/$comparison" "$run/$figure" "$stage/"
for name in source_12000 camera_manifests octree_pixel_mixed_12k; do
    ln -s "$PWD/$archive/$name" "$stage/$name"
done
python3 scripts/summarize_source_view_supervision.py "$stage" "$archive/evggs_mvsec_aligned.json" \
    "$stage/replay.json" --rgb-teacher --archived
python3 - "$stage/$comparison" "$stage/replay.json" <<'PY'
import json
from pathlib import Path
import sys

record, replay = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
del record['initial_checkpoint'], record['checkpoints']
if record != replay:
    raise ValueError('Archived RGB teacher scores do not reproduce the server summary')
PY
mkdir -p "$archive/$arm"
cp "$stage/$arm/"* "$archive/$arm/"
cp "$stage/$comparison" "$archive/"
cp "$stage/$figure" paper/
python3 scripts/build_run_manifest.py
