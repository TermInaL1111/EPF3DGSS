#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
step="${1:?Specify 4000 or 8000}"
case "$step" in
    4000) val=004034 ;;
    8000) val=008068 ;;
    *) exit 2 ;;
esac
root="${2:-/data/userwj/epf-runs/gaussian_adapters_20261203}"
out="$root/milestone_$step.json"
for arm in subpixel multiscale; do
    while [[ ! -s "$root/${arm}_train/val_$val.json" ]]; do
        if ! systemctl --user is-active --quiet "epf-1203-$arm.service"; then
            echo "$arm stopped before validation $val" >&2
            exit 1
        fi
        sleep 300
    done
done
if [[ ! -s "$out" ]]; then
    python scripts/summarize_gaussian_adapters.py "$root" results --milestone "$step" --out "$out"
fi
