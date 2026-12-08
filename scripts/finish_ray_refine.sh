#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
work="$run/ray_heads_1208"
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
export TORCH_EXTENSIONS_DIR="$run/epf_render_attribute_extensions"
for name in depth-full gray-full joint-full supervised-queued; do
    while systemctl --user is-active --quiet "epf-1208-rays-$name.service"; do sleep 600; done
    test -s "$work/${name%-*}_train/wide.json"
done
python scripts/audit_ray_heads.py --refine > "$work/refine.tmp"
mv "$work/refine.tmp" "$work/refine.json"
python - "$work" <<'PYSELECT'
from pathlib import Path
from statistics import fmean
import json,sys
work = Path(sys.argv[1])
report = json.loads((work/'refine.json').read_text())
candidates = [a for a in ('depth','gray','joint','supervised') if report[a]['selected']]
gains = {a:fmean(report[a]['delta_db'][k] for k in ('dsec','eventscape','wide')) for a in candidates}
ordered = sorted(gains,key=gains.get,reverse=True)
(work/'refine_selection.json').write_text(json.dumps(dict(gains=gains,ordered=ordered),indent=2)+'\n')
(work/'refine_selected.txt').write_text(''.join(a+'\n' for a in ordered))
PYSELECT
source scripts/ray_holdout_common.sh
mapfile -t selected < "$work/refine_selected.txt"
evaluate() (
    holdout "$1" "$2"
    python scripts/audit_nvs_holdout_rasters.py "$work" "$work" plane "$1" --in-place > "$work/$1.holdout.tmp"
    mv "$work/$1.holdout.tmp" "$work/$1.holdout.json"
)
for ((i=0; i<${#selected[@]}; i+=2)); do
    evaluate "${selected[i]}" 0 &
    pid=$!
    if ((i+1<${#selected[@]})); then evaluate "${selected[i+1]}" 1; fi
    wait "$pid"
done
