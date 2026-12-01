#!/usr/bin/env bash
# Replay the two extra cohorts fixed before their first render was scored.
set -euo pipefail
cd "$(dirname "$0")/.."
run=/data/userwj/epf-runs/inceventgs
failed=0
for entry in eventscape:eventscape_town05_seq1_0 dsec:dsec_zurich_01_a_2; do
    domain="${entry%%:*}"
    clip="${entry#*:}"
    workspace="$run/${clip}_holdout14"
    mkdir -p "$workspace"
    if [[ -s "$workspace/paired.json" && -s "$workspace/paired.npz" ]]; then
        continue
    fi
    mode=all
    if [[ -s "$workspace/event_only/scene.pt" ]]; then
        mode=score
    fi
    bash scripts/run_inceventgs_pair.sh "$domain" "$mode" "$clip" >> "$workspace/benchmark.log" 2>&1 || failed=1
done
exit "$failed"
