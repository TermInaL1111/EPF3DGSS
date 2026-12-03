#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
phase="${1:?Specify smoke, validation or holdout}"
gpu="${2:?Specify GPU 0 or 1}"
case "$phase" in smoke|validation|holdout) ;; *) exit 2 ;; esac
case "$gpu" in 0|1) ;; *) exit 2 ;; esac
work="${3:-/data/userwj/epf-runs/qk_band_20261203}"
export EPF_FEATURE_SWAP_GPU="$gpu"
export PYTHONPATH="$PWD:$PYTHONPATH"
test -s "$work/train_audit.json"

for arm in highpass lowpass; do
    export EPF_FEATURE_SWAP_DONOR="$work/${arm}_train/frozen_scene.pt"
    out="$work/${arm}_feature_only"
    case "$phase" in
        validation)
            test -s "$out/smoke/short/val_000000.json"
            test -s "$out/smoke/wide.json"
            ;;
        holdout)
            if ! python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' \
                    "$out/validation/comparison.json"; then
                continue
            fi
            ;;
    esac
    for mode in short wide; do
        bash scripts/run_dvlt_feature_swap.sh "$mode" "$phase" "$out"
    done
    if [[ "$phase" != smoke && ! -s "$out/$phase/comparison.json" ]]; then
        python scripts/summarize_dvlt_feature_swap.py "$phase" "$out/$phase" results \
            "$out/$phase/comparison.json" --qk-audit "$work/train_audit.json" --qk-band "$arm"
    fi
done
