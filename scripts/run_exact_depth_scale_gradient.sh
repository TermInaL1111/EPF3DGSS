#!/usr/bin/env bash
# Compare the exact gradient against the archived stop-gradient arm at the same weight.
set -euo pipefail
cd "$(dirname "$0")/.."
run=/data/userwj/epf-runs
backups="$run/weight_backups"
case "${1:?Choose weak or strong}" in
    weak)
        export EPF_METRIC_WEIGHT=0.05 EPF_METRIC_GPU=0
        existing=eventscape_metric_boundary_weak
        ;;
    strong)
        export EPF_METRIC_WEIGHT=0.20 EPF_METRIC_GPU=1
        existing=eventscape_metric_boundary
        ;;
    *) exit 2 ;;
esac
export EPF_METRIC_EXACT_GRADIENT=1 EPF_METRIC_TILE_WEIGHT=0
export EPF_METRIC_BOUNDARY_DIR="eventscape_metric_boundary_exact_$1"
export EPF_METRIC_GPU_LOCK="epf-gpu${EPF_METRIC_GPU}-exact-scale.lock"
backup="$backups/2026-12-02_exact_depth_scale/$1"
out="$run/$EPF_METRIC_BOUNDARY_DIR"
old="$run/$existing/training/config.json"
mkdir -p "$backup"
cmp "$run/eventscape_realm_20k/geometry/latest.pt" \
    "$backups/2026-12-02_depth_sweep/event_dvlt_realm_20k.pt"
cmp "$run/visibility_fusion/visibility/step_012000.pt" \
    "$backups/2026-12-02_depth_sweep/octree_visibility_12k.pt"
bash scripts/run_metric_boundary_ablation.sh smoke
bash scripts/run_metric_boundary_ablation.sh full
python3 - "$old" "$out/training/config.json" <<'PY'
import json
import sys
from pathlib import Path

reference,variant = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
reference.setdefault('tile_weight',0)
assert variant.pop('exact_scale_gradient') is True
if reference != variant:
    raise ValueError('Exact-centering training differs beyond scale gradient')
PY
cp --reflink=auto "$out/training/config.json" "$out"/training/step_*.pt "$backup/"
(cd "$backup" && sha256sum config.json step_*.pt > SHA256SUMS && sha256sum -c SHA256SUMS)
bash scripts/run_metric_boundary_nvs.sh full
