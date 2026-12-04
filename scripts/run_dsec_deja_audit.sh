#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD:$PYTHONPATH"
run=/data/userwj/epf-runs
out="$run/deja_audit_1204"
mkdir -p "$out"
exec 9>"$run/epf-gpu0.lock"
flock 9
for phase in smoke full; do
    flags=()
    [[ "$phase" != smoke ]] || flags=(--limit 2)
    for width in 224 504; do
        dest="$out/${phase}_$width.json"
        [[ ! -s "$dest" ]] || continue
        python -u scripts/audit_dsec_deja.py "$EPF_DSEC" "$EPF_ASSETS" "$run" "$dest" --width "$width" "${flags[@]}"
    done
done
