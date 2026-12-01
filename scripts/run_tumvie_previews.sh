#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=1

run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
root=/data/userwj/datasets/TUM-VIE
out="$run/tumvie_epf_previews"
weights="$run/visibility_fusion/visibility/step_012000.pt"
sequences=(mocap-desk mocap-1d-trans mocap-3d-trans mocap-6dof)
mkdir -p "$out"

calibration() {
    case "$1" in
        mocap-desk*) echo A ;;
        *) echo B ;;
    esac
}

for seq in "${sequences[@]}"; do
    prepared="$out/$seq-prepared"
    if [[ ! -d "$prepared" ]]; then
        python -u prepare_inceventgs_tumvie.py "$root" "$seq" "$prepared" --calibration "$(calibration "$seq")"
    fi
done

exec 9>"$run/epf-gpu1.lock"
flock 9
for seq in "${sequences[@]}"; do
    track="$run/tumvie_epf_trajectory/$seq.json"
    if [[ -s "$out/$seq/previews.json" ]]; then continue; fi
    read -r -a targets < <(python - "$track" <<'PY'
import json
from pathlib import Path
import sys

frames = json.loads(Path(sys.argv[1]).read_text())['frames']
if len(frames) != 40 or frames != list(range(frames[0], frames[0] + 40)):
    raise ValueError('Previews require a contiguous 40-frame track')
print(*(frames[index] for index in (3, 10, 20, 30, 37)))
PY
    )
    python -u render_tumvie_examples.py "$out/$seq-prepared" "$EPF_ASSETS" "$weights" "$track" "$out/$seq" \
        --calibration "$(calibration "$seq")" --targets "${targets[@]}"
done
