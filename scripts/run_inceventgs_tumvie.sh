#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo="$PWD"
source scripts/server_env.sh
gpu="${EPF_INCEVENTGS_GPU:-0}"
case "$gpu" in 0|1) ;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="$gpu"
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$deps/inceventgs-python:$PYTHONPATH"
prepared="$(realpath -e "$1")"
workspace="$(realpath -m "$2")"
mode="${3:-run}"
protocol="$(realpath -e "${4:-$repo/results/tumvie/desk2_common_query_protocol.json}")"
case "$mode" in check|run|common-check|common-run) ;; *) exit 2;; esac
mkdir -p "$workspace"
cd "$deps/IncEventGS"
python - "$prepared" "$workspace" "$EPF_ASSETS/inceventgs_marigold" "$mode" \
    "$protocol" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

from config import load_config
from datasets.dataset import get_dataset
import numpy as np
import yaml

prepared, out, marigold = map(Path,sys.argv[1:4])
mode = sys.argv[4]
common = mode.startswith('common-')
protocol = json.loads(Path(sys.argv[5]).read_bytes()) if common else None
sequence = protocol['sequence'] if common else 'mocap-desk2'
if sequence not in ('mocap-desk2', 'mocap-desk'):
    raise ValueError('Unsupported TUM-VIE common sequence')
config_path = Path('configs/TUM_VIE') / f'{sequence}.yaml'
cfg = load_config(str(config_path))
cfg['data'].update(datadir=str(prepared),output=str(out),exp_name='event_only',num_workers=0)
cfg['depthEst_pretrained_model_path'] = str(marigold)
if cfg['use_gt_pose_to_opt'] or cfg['mapping']['use_rgb_loss']:
    raise ValueError('Expected the upstream event-only pose configuration')
count = 40
if common:
    if sha256(config_path.read_bytes()).hexdigest() != protocol['published_inceventgs_config_sha256']:
        raise ValueError('TUM-VIE upstream configuration changed')
    frames = protocol['fit_frames']
    count = len(frames)
    if frames != list(range(frames[0], frames[0] + count)):
        raise ValueError('TUM-VIE fit frames must be contiguous')
    cfg['data'].update(training_start_index=frames[0], training_end_index=frames[-1] + 1)
    cfg['evaluate_img'] = False
config = out/'tumvie_config.yaml'
serialized = yaml.safe_dump(cfg, sort_keys=False)
if common and config.exists() and config.read_text() != serialized:
    raise ValueError('This workspace already has a different fit configuration')
with config.open('w') as stream:
    yaml.safe_dump(cfg,stream,sort_keys=False)
if mode in ('check', 'common-check'):
    dataset = get_dataset(dict(cfg,evaluate_img=False))
    timestamps = dataset.poses_ts
    if len(timestamps) != count or not (np.diff(timestamps) > 0).all():
        raise ValueError(f'The selected IncEventGS {sequence} configuration expects {count} consecutive timestamps')
    print('Upstream TUM-VIE loader:',len(timestamps),'timestamps,',len(dataset.events),'events')
    if common:
        raw_times = dataset.events[:, 2]
        if list(dataset.selected_frame_ids) != frames or raw_times[-1] >= protocol['targets'][0]['timestamp_us'] * 1e-6:
            raise ValueError('Wrong fit frames or query-time events present')
        # NumPy compares the upstream float32 timestamp column to float32 bounds
        # inside get_event_chunk. Verify each exact packet against that loader.
        boundaries = np.searchsorted(raw_times, timestamps.astype(raw_times.dtype))
        intervals = []
        for i, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])):
            packet = dataset[i]['events']
            if hi <= lo or not np.array_equal(packet, dataset.events[lo:hi]):
                raise ValueError(f'Wrong upstream packet at {frames[i+1]}')
            intervals.append(dict(frame=frames[i+1], events=len(packet), sha256=sha256(packet).hexdigest()))
        report = dict(frames=frames, timestamps_s=timestamps.tolist(),
                      padded_events=len(raw_times), packets=intervals,
                      fit_config_sha256=sha256(config.read_bytes()).hexdigest())
        (out/'upstream_fit_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
PY
if [[ "$mode" == run || "$mode" == common-run ]]; then
    test -s "$EPF_ASSETS/inceventgs_marigold/unet/diffusion_pytorch_model.safetensors"
    test -s "$EPF_ASSETS/inceventgs_marigold/marigold_depth_estimation.py"
    exec 9>"/data/userwj/epf-runs/epf-gpu${gpu}.lock"
    flock 9
    cmd=(main.py --config "$workspace/tumvie_config.yaml")
    if [[ "$mode" == common-run ]]; then
        test -s "$workspace/upstream_fit_audit.json"
        cmd=("$repo/scripts/run_inceventgs_export.py" "$deps/IncEventGS" "$workspace/tumvie_config.yaml")
    fi
    /usr/bin/time -f 'elapsed_seconds=%e max_rss_kib=%M' python -u "${cmd[@]}"
fi
