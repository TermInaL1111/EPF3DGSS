"""Freeze the Zurich 01 validation and Zurich 03 development pose cohorts."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from dsec_data import DSECSequence
from prepare_dsec_lidar_reference import align_windows, pose_trajectory


OFFSETS = (0,10,20,30,40,50)


def prepare(args):
    wide = json.loads(args.wide.read_text())
    split = json.loads(args.split.read_text())
    if wide['source_offsets'] != [0,50] or wide['event_window_us'] != 50000:
        raise ValueError('Expected the frozen DSEC 50-frame cohort')
    group = 'strict_holdout' if args.strict_holdout else 'validation'
    sequence_keys = split['test' if args.strict_holdout else 'val']
    selected = {name:[dict(frames=[window['frames'][o] for o in OFFSETS],
                           event_c2w=[window['event_c2w'][o] for o in OFFSETS])
                      for window in wide['sequences'][name]['windows']] for name in sequence_keys}
    protocol = dict(source_offsets=OFFSETS,event_window_us=50000,reference='DSEC LiDAR KISS-ICP',
                    wide_manifest_sha256=sha256(args.wide.read_bytes()).hexdigest())
    if args.strict_holdout:
        return dict(protocol,strict_holdout=selected,excluded_strict_holdout=[])
    sequence = 'zurich_city_03_a'
    if sequence not in split['train'] or sequence in (set(split['val']) | set(split['test'])):
        raise ValueError('Unexpected position of Zurich 03 in the DSEC split')
    drive = args.odometry/'zurich_city_03'
    times,poses,_,_ = pose_trajectory(drive/'lidar_imu.bag')
    with closing(DSECSequence(args.root,sequence,window_us=50000,monocular=True)) as source:
        frames = set(source.indices)
        candidates = [[i+o for o in OFFSETS] for i in sorted(frames)
                      if all(i+o in frames for o in OFFSETS)
                      and np.diff(source.times[i:i+OFFSETS[-1]+1]).max() <= 150000]
        aligned = align_windows(args.root,sequence,candidates,drive,times,poses)
    kept = []
    for window in aligned.values():
        if not kept or window['frames'][0] > kept[-1]['frames'][-1]:
            kept.append(dict(frames=window['frames'],event_c2w=window['event_c2w']))
    if not kept:
        raise ValueError('Zurich 03 does not have a synchronized 50-frame span')
    return dict(protocol,**{group:selected},geometry_development={sequence:kept},
                excluded_strict_holdout=split['test'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','odometry','wide','split','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--strict-holdout',action='store_true')
    args = p.parse_args()
    report = prepare(args)
    temporary = args.out.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')
    temporary.replace(args.out)
