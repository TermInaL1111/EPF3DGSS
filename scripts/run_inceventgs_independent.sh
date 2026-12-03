#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
run=/data/userwj/epf-runs/inceventgs
cohort=results/inceventgs_local/independent_cohort_1203.json
out="$run/independent_summary_1203"
mkdir -p "$out"
python - "$cohort" "$run" <<'PY' > "$out/verified_clips.txt"
from hashlib import file_digest
import json
from pathlib import Path
import sys

cohort, run = map(Path, sys.argv[1:])

def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()

for expected in json.loads(cohort.read_text())['cohorts']:
    clip, dataset = expected['clip'], expected['dataset']
    folder = run / f'{clip}_holdout14'
    fit = folder / 'fit_input'
    meta = json.loads((fit / 'export.json').read_text())
    source = json.loads((run / clip / 'export.json').read_text())
    if (meta['frame_ids'] != expected['fitted_frames'] or source['frame_ids'][14:] != expected['target_frames']
            or meta['event_count'] != expected['event_count'] or meta['seconds'] != expected['event_span_seconds']
            or digest(Path(meta['reference_source'])) != expected['reference_sha256']
            or digest(folder / 'clip_config.yaml') != expected['config_sha256']
            or digest(fit / 'event_threshold_0.1/gray_events_data.npy') != expected['event_sha256']):
        raise ValueError(f'{clip}: independent cohort inputs changed')
    print(dataset, clip)
PY
if [[ "${1:-run}" == check ]]; then
    cat "$out/verified_clips.txt"
    exit 0
fi
while read -r dataset clip; do
    folder="$run/${clip}_holdout14"
    if [[ -s "$folder/paired.json" && -s "$folder/paired.npz" ]]; then
        continue
    fi
    mode=all
    [[ ! -s "$folder/event_only/scene.pt" ]] || mode=score
    bash scripts/run_inceventgs_pair.sh "$dataset" "$mode" "$clip"
done < "$out/verified_clips.txt"
python scripts/summarize_inceventgs_benchmark.py "$cohort" "$run" "$out"
export PYTHONPATH="$PWD:$PYTHONPATH"
if [[ ! -s "$out/common_inputs_audit.json" ]]; then
    python scripts/audit_inceventgs_common_inputs.py "$cohort" "$run" "$EPF_DSEC" \
        /data/userwj/datasets/EventScape/Town05_test.zip "$out/common_inputs_audit.json"
fi
if [[ ! -s "$out/upstream_photometry_audit.json" ]]; then
    python scripts/audit_inceventgs_photometry.py \
        /data/userwj/projects/epf-deps/IncEventGS/metrics/event_nerf/comppsnr.py "$out/upstream_photometry_audit.json" \
        "$run/dsec_zurich_01_b_2_holdout14/paired.json" "$run/eventscape_town05_seq105_0_holdout14/paired.json"
fi
