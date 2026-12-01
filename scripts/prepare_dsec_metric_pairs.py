"""Synchronize training-only pairs to metric DSEC LiDAR poses."""

import argparse
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from dsec_data import DSECSequence
from prepare_dsec_lidar_reference import align_windows, pose_trajectory


GAPS = (2, 10, 26, 50)


def prepare(root, odometry, split_path, drives, count):
    split = json.loads(split_path.read_text())
    training = [name for name in split['train'] if name.rsplit('_', 1)[0] in drives]
    if set(training) & (set(split['val']) | set(split['test'])):
        raise ValueError('Overlapping DSEC splits')
    if {name.rsplit('_', 1)[0] for name in training} != set(drives):
        raise ValueError('Every LiDAR drive must belong to DSEC training')
    trajectories = {}
    drive_records = {}
    pairs = []
    for name in training:
        drive = name.rsplit('_', 1)[0]
        directory = odometry / drive
        if drive not in trajectories:
            bag = directory / 'lidar_imu.bag'
            timestamps, poses, _, _ = pose_trajectory(bag)
            trajectories[drive] = (timestamps, poses)
            with bag.open('rb') as data:
                drive_records[drive] = dict(scans=len(timestamps), sha256=file_digest(data, 'sha256').hexdigest())
        accepted = {}
        with closing(DSECSequence(root, name, window_us=50000, monocular=True)) as source:
            frames = {frame for frame in source.indices if
                      (source.root / 'disparity' / 'event' / f'{frame:06}.png').is_file()}
            for gap in GAPS:
                candidates = [[i, i+gap] for i in sorted(frames)
                              if i+gap in frames and np.diff(source.times[i:i+gap+1]).max() <= 150000]
                synced = list(align_windows(root, name, candidates, directory, *trajectories[drive]).values())
                chosen = np.linspace(0, len(synced)-1, min(count, len(synced)), dtype=int)
                accepted[gap] = len(chosen)
                for index in chosen:
                    row = synced[index]
                    pairs.append(dict(sequence=name, drive=drive, frames=row['frames'],
                                      timestamps_us=[int(source.times[i]) for i in row['frames']],
                                      event_c2w=row['event_c2w'], max_lidar_bracket_s=row['max_lidar_bracket_s']))
        print(name, accepted, flush=True)
    if not pairs:
        raise ValueError('No synchronized training pairs')
    return dict(train_sequences=training, validation_sequences=split['val'],
                strict_holdout_sequences=split['test'], reference='DSEC LiDAR KISS-ICP', event_window_us=50000,
                depth_cap_m=50., selected_per_gap=count, gaps=GAPS, drives=drive_records, pairs=pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'odometry', 'split', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--drives', nargs='+', required=True)
    parser.add_argument('--per-gap', type=int, default=32)
    args = parser.parse_args()
    if args.per_gap < 1:
        parser.error('Expected a positive pair count')
    report = prepare(args.root, args.odometry, args.split, args.drives, args.per_gap)
    temporary = args.out.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n')
    temporary.replace(args.out)
