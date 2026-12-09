#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
gpu="${REPLICA_GPU:-1}"
case "$gpu" in 0|1) ;; *) exit 2 ;; esac
export CUDA_VISIBLE_DEVICES="$gpu"

root="$(realpath -e "${1:?Provide the extracted IncEventGS event_replica directory}")"
shift
run=/data/userwj/epf-runs
deps=/data/userwj/projects/epf-deps
weights="${REPLICA_WEIGHTS:-$run/visibility_fusion/visibility/step_012000.pt}"
out="${REPLICA_OUT:-$run/replica_epf}"
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
if [[ "$#" == 0 ]]; then
    set -- office0 room2 room0 office2 office3
fi

for scene in "$@"; do
    case "$scene" in office0|room2|room0|office2|office3) ;; *) exit 2 ;; esac
    test -s "$root/$scene/event_threshold_0.1/gray_events_data.npy"
    test -s "$root/$scene/traj.txt"
    test -s "$root/$scene/poses_ts.txt"
done

exec 9>"$run/epf-gpu$gpu.lock"
flock 9
for scene in "$@"; do
    if [[ -s "$out/$scene/results.json" ]]; then continue; fi
    printf '%s  %s  %s\n' "$(date -u +%FT%TZ)" "$scene" "$weights"
    python -u evaluate_replica_epf.py "$root/$scene" "$deps/IncEventGS/configs/SimuEvent/replica_$scene.yaml" \
        "$EPF_ASSETS" "$weights" "$out/$scene"
done
