#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
gpu="${1:?Specify physical GPU 0 or 1}"
run=/data/userwj/epf-runs
out="${2:-$run/gaussian_factorial_20261203}"
selection="$run/gaussian_adapters_20261203/selection.json"
while systemctl --user is-active --quiet epf-1203-adapter-validation.timer ||
      systemctl --user is-active --quiet epf-1203-adapter-validation.service; do
    sleep 600
done
test -s "$selection"
scripts/evaluate_gaussian_factorial.sh validation all "$gpu" "$out"
if [[ ! -s "$out/validation/comparison.json" ]]; then
    python scripts/summarize_gaussian_factorial.py validation "$out" results "$out/validation/comparison.json"
fi
if ! python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$out/validation/comparison.json"; then
    exit 0
fi
scripts/evaluate_gaussian_factorial.sh holdout all "$gpu" "$out"
if [[ ! -s "$out/holdout/comparison.json" ]]; then
    python scripts/summarize_gaussian_factorial.py holdout "$out" results "$out/holdout/comparison.json"
fi
