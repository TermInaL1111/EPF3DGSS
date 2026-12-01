#!/usr/bin/env bash
# Use the left-event intervals of the five upstream IncEventGS TUM-VIE configs.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
case "${1:-1}" in
    0|1) export CUDA_VISIBLE_DEVICES="${1:-1}" ;;
    *) exit 2 ;;
esac
run=/data/userwj/epf-runs
root=/data/userwj/datasets/TUM-VIE
config=/data/userwj/projects/epf-deps/IncEventGS/configs/TUM_VIE
out="$run/tumvie_epf_trajectory"
mkdir -p "$out"
exec 9>"$run/epf-gpu${CUDA_VISIBLE_DEVICES}.lock"
flock 9

for seq in mocap-desk2 mocap-desk mocap-1d-trans mocap-3d-trans mocap-6dof; do
    if [[ -s "$out/$seq.json" ]]; then continue; fi
    cal=B
    case "$seq" in mocap-desk*) cal=A ;; esac
    read -r start stop < <(python - "$config/$seq.yaml" <<'PY'
from pathlib import Path
import sys
import yaml

data = yaml.safe_load(Path(sys.argv[1]).read_text())['data']
if data['interval_selection']!=1 or data['upsample_ts_factor']!=1:
    raise ValueError('The EPF cohort uses original visual frame timestamps')
print(data['training_start_index'],data['training_end_index'])
PY
    )
    python -u evaluate_tumvie_trajectory.py "$root" "$EPF_ASSETS" \
        "$run/eventscape_realm_20k/geometry/latest.pt" "$out/$seq.json" \
        --sequence "$seq" --calibration "$cal" --start "$start" --stop "$stop"
done
