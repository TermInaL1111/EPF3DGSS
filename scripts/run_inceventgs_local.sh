#!/usr/bin/env bash
# Run the upstream Replica loader on an exported local clip, with measured cameras reserved for scoring.
set -euo pipefail
cd "$(dirname "$0")/.."
repo="$PWD"
source scripts/server_env.sh
device="${EPF_INCEVENTGS_GPU:-0}"
case "$device" in 0|1) export CUDA_VISIBLE_DEVICES="$device" ;; *) exit 2 ;; esac
deps=/data/userwj/projects/epf-deps
# Keep the upstream fitter on its own dependency overlay. The paired EPF
# scorer adds OctreeSplat dependencies whose NumPy version breaks Numba.
export PYTHONPATH="$deps/inceventgs-python"
clip="$(realpath -e "$1")"
workspace="$(realpath -m "$2")"
marigold="$EPF_ASSETS/inceventgs_marigold"
mode="${3:-run}"
fit_count="${4:-0}"
case "$mode" in check|run) ;; *) exit 2;; esac
cd "$deps/IncEventGS"
mkdir -p "$workspace"
if [[ "$fit_count" != 0 ]]; then
    python "$repo/scripts/prepare_inceventgs_fit.py" "$clip" "$workspace/fit_input" "$fit_count"
    clip="$workspace/fit_input"
fi

python - "$clip" "$workspace" "$marigold" "$mode" "$fit_count" <<'PY'
import json
from pathlib import Path
import sys

from config import load_config
from datasets.dataset import get_dataset
import numpy as np
import yaml

clip, workspace, marigold = map(Path, sys.argv[1:4])
mode = sys.argv[4]
meta = json.loads((clip / 'export.json').read_text())
config = load_config('configs/SimuEvent/replica_room0.yaml')
fit_count = int(sys.argv[5]) or len(meta['frame_ids'])
if not config['initialization']['num_frames_for_init'] < fit_count <= len(meta['frame_ids']):
    raise ValueError('The fit prefix must cover initialization and lie within the clip')
w, h = meta['image_size']
k = meta['intrinsics']
config['cam'].update(W=w, H=h, fx=k[0][0], fy=k[1][1], cx=k[0][2], cy=k[1][2])
config['data'].update(datadir=str(clip), output=str(workspace), exp_name='event_only',
                      training_start_index=0, training_end_index=fit_count,
                      interval_selection=1, num_workers=0)
config['depthEst_pretrained_model_path'] = str(marigold)
config.update(use_gt_pose_to_opt=False, opt_pose=True, evaluate_img=False,
              polarity_offset=0.0, save_model=True)
config['mapping']['use_rgb_loss'] = False
config['event']['threshold'] = 0.2 if meta['dataset'] == 'dsec' else 0.1
if meta['dataset'] == 'eventscape':
    fallback = load_config('configs/SimuEvent/simu_event.yaml')
    for stage in ('initialization', 'BA'):
        for key in ('min_n_winsize', 'max_n_winsize'):
            config[stage][key] = fallback[stage][key]
path = workspace / 'clip_config.yaml'
if path.exists():
    previous = yaml.safe_load(path.read_text())
    if previous['data']['datadir'] != str(clip) or previous['data']['training_end_index'] != fit_count:
        raise ValueError('Workspace already belongs to a different clip or fitting split')
with path.open('w') as stream:
    yaml.safe_dump(config, stream, sort_keys=False)
if mode == 'check':
    dataset = get_dataset(config)
    counts = []
    boundaries = np.searchsorted(dataset.events[:,2],dataset.poses_ts.astype(dataset.events.dtype))
    for i,(lo,hi) in enumerate(zip(boundaries,boundaries[1:])):
        loaded = dataset[i]['events']
        if not np.array_equal(loaded,dataset.events[lo:hi]):
            raise ValueError('Upstream event intervals disagree with shared EPF packet boundaries')
        counts.append(len(loaded))
    if len(counts) != fit_count - 1 or not min(counts):
        raise ValueError('The upstream loader must provide all fitted event intervals')
    init_frames = config['initialization']['num_frames_for_init']
    if sum(counts[:init_frames]) <= config['initialization']['max_n_winsize'] + 10:
        raise ValueError('The first event batch is smaller than the initialization sampling window')
    if counts != meta['event_counts_per_interval'][:fit_count - 1]:
        # Upstream rounds event times to float32, which may move boundary events.
        print('Float32 interval-count differences:',
              [a-b for a,b in zip(counts, meta['event_counts_per_interval'])])
    print(f'{meta["sequence"]}: upstream loader verified {len(counts)} intervals, min={min(counts)} events')
PY

if [[ "$mode" == run ]]; then
    test -s "$marigold/marigold_depth_estimation.py"
    exec 9>"/data/userwj/epf-runs/epf-gpu$device.lock"
    flock 9
    /usr/bin/time -f 'elapsed_seconds=%e max_rss_kib=%M' python -u "$repo/scripts/run_inceventgs_export.py" \
        "$deps/IncEventGS" "$workspace/clip_config.yaml"
fi
