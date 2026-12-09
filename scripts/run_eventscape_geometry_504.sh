#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH"
run=/data/userwj/epf-runs
out="$run/eventscape_geometry_504_1209"
mkdir -p "$out"
exec 9>"$run/epf-gpu0.lock"
flock 9

weight="$run/eventscape_realm_20k/geometry/latest.pt"
for phase in smoke full; do
    flags=()
    if [[ "$phase" == smoke ]]; then flags=(--limit 2); fi
    result="$out/$phase.json"
    if [[ ! -s "$result" ]]; then
        python -u evaluate_eventscape_geometry.py /data/userwj/datasets/EventScape/Town05_test.zip \
            "$EPF_ASSETS" "$run/eventscape_rgbd_cameras/geometry_test.json" \
            "$weight" "$weight" "$result" --original-only --width 504 "${flags[@]}"
    fi
    python - "$result" "$phase" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
assert report['geometry_input_grid'] == [504, 378] and report['pointmap_grid'] == [224, 168]
assert report['windows'] == (2 if sys.argv[2] == 'smoke' else 948)
assert report['summary']['realm']['calibrated_point_absrel'] > 0
PY
done

archive=results/monocular_geometry/eventscape_504_1209
mkdir -p "$archive"
python scripts/audit_eventscape_geometry_504.py "$out/full.json" > "$archive/comparison.tmp"
cp "$out"/{smoke,full}.json "$archive/"
mv "$archive/comparison.tmp" "$archive/comparison.json"
(cd "$archive"; sha256sum smoke.json full.json comparison.json > archive.sha256)
