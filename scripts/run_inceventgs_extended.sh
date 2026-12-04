#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
root=/data/userwj/epf-runs/inceventgs
work="$root/extended_20261204"
mode="${1:?Specify prepare, run or summarize}"
deps=/data/userwj/projects/epf-deps
eventscape=/data/userwj/datasets/EventScape/Town05_test.zip
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH"
queries=("$work/cohort.json" "$root" "$EPF_DSEC" "$eventscape" "$work/query_registration.json")
if [[ "$mode" == prepare ]]; then
    mkdir -p "$work"
    refs=(
        "$EPF_DSEC" /data/userwj/datasets/DSEC/odometry "$eventscape"
        "$deps/IncEventGS/configs/SimuEvent" "$work"
    )
    if [[ ! -s "$work/dsec_reference.json" || ! -s "$work/eventscape_reference.json" ]]; then
        PYTHONPATH="$PYTHONPATH:$deps/kiss-icp-1.3.0" python scripts/prepare_inceventgs_extended_reference.py "${refs[@]}"
    fi
    for domain in dsec eventscape; do
        data="$EPF_DSEC"
        [[ "$domain" != eventscape ]] || data="$eventscape"
        read -r clip sequence start < <(python - "$work/${domain}_reference.json" "$domain" <<'PY'
import json
from pathlib import Path
import sys
rows = json.loads(Path(sys.argv[1]).read_bytes())['sequences']
sequence, = rows
start, = rows[sequence]
print(f'{sys.argv[2]}_{sequence.lower().replace("/", "_")}_{start}', sequence, start)
PY
        )
        if [[ ! -s "$root/$clip/export.json" ]]; then
            python prepare_inceventgs_clip.py "$domain" "$data" "$work/${domain}_reference.json" \
                "$sequence" "$start" "$root/$clip"
        fi
        bash scripts/run_inceventgs_local.sh "$root/$clip" "$root/${clip}_holdout28" check 28
        printf '%s\n' "$clip" > "$work/$domain.clip"
    done
    python - "$root" "$work" <<'PY'
import json
from pathlib import Path
import sys
from summarize_inceventgs_benchmark import digest

root, work = map(Path, sys.argv[1:])
cohorts = []
for domain, split in (('dsec', 'sequence_validation'), ('eventscape', 'town05_test')):
    clip = (work / f'{domain}.clip').read_text().strip()
    workspace = root / f'{clip}_holdout28'
    metadata = json.loads((workspace / 'fit_input/export.json').read_bytes())
    full = json.loads((root / clip / 'export.json').read_bytes())
    fitted, targets = metadata['frame_ids'], full['frame_ids'][28:]
    if len(fitted) != 28 or len(targets) != 4 or fitted[-1] >= targets[0]:
        raise ValueError('A longer cohort requires 28 fit frames and four future queries')
    cohorts.append(dict(clip=clip, dataset=domain, sequence=metadata['sequence'], split=split,
                        fitted_frames=fitted, target_frames=targets, event_count=metadata['event_count'],
                        event_span_seconds=metadata['seconds'],
                        event_sha256=digest(workspace / 'fit_input/event_threshold_0.1/gray_events_data.npy'),
                        config_sha256=digest(workspace / 'clip_config.yaml'),
                        reference_sha256=digest(Path(metadata['reference_source'])), reference=metadata['reference']))
path = work / 'cohort.json'
report = dict(fit='Common 28-frame prefix and four future camera queries', cohorts=cohorts)
payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
if path.is_file() and path.read_text() != payload:
    raise ValueError('The registered extended cohort already differs')
path.write_text(payload)
PY
    CUDA_VISIBLE_DEVICES='' python scripts/audit_inceventgs_common_inputs.py "${queries[@]}" --register-queries
    exit 0
fi
CUDA_VISIBLE_DEVICES='' python scripts/audit_inceventgs_common_inputs.py "${queries[@]}" --verify-queries
if [[ "$mode" == run ]]; then
    domain="${2:?Specify dsec or eventscape}"
    gpu="${3:?Specify physical GPU 0 or 1}"
    case "$domain" in dsec|eventscape) ;; *) exit 2 ;; esac
    expected=$(python - "$work/cohort.json" "$domain" "$root" <<'PY'
import json
from pathlib import Path
import sys
from summarize_inceventgs_benchmark import digest

cohort, domain, root = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
row, = [x for x in json.loads(cohort.read_bytes())['cohorts'] if x['dataset'] == domain]
workspace = root / f'{row["clip"]}_holdout28'
fit = workspace / 'fit_input'
if (digest(workspace/'clip_config.yaml') != row['config_sha256']
        or digest(fit/'event_threshold_0.1/gray_events_data.npy') != row['event_sha256']):
    raise ValueError('Locked event prefix or fitter configuration changed')
print(row['clip'])
PY
    )
    export EPF_INCEVENTGS_GPU="$gpu"
    folder="$root/${expected}_holdout28"
    if [[ -s "$folder/paired.json" && -s "$folder/paired.npz" ]]; then exit 0; fi
    phase=all
    [[ ! -s "$folder/event_only/scene.pt" ]] || phase=score
    bash scripts/run_inceventgs_pair.sh "$domain" "$phase" "$expected" 28
elif [[ "$mode" == summarize ]]; then
    out="$work/summary"
    python scripts/summarize_inceventgs_benchmark.py "$work/cohort.json" "$root" "$out"
    if [[ ! -s "$out/common_inputs_audit.json" ]]; then
        python scripts/audit_inceventgs_common_inputs.py "$work/cohort.json" "$root" "$EPF_DSEC" "$eventscape" \
            "$out/common_inputs_audit.json"
    fi
    for domain in dsec eventscape; do
        read -r clip < "$work/$domain.clip"
        report="$out/$clip/paired.json"
        replay="$out/$clip/cpu_replay.json"
        test -s "$report"
        if [[ ! -s "$replay" ]]; then
            CUDA_VISIBLE_DEVICES='' python scripts/recompute_inceventgs_pair.py "$report" > "$replay.tmp"
            mv "$replay.tmp" "$replay"
        fi
    done
else
    exit 2
fi
