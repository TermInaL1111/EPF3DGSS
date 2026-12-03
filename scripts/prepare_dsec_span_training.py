"""Prepare matched short and wide source views from DSEC training drives."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from dsec_data import DSECSequence
from prepare_dsec_lidar_reference import align_windows, pose_trajectory


# Short supervision uses the same two source offsets as the mixed baseline.
# Each wider pair has one interpolation target and one future target.
SPANS = {2: (4,), 12: (6, 15), 24: (12, 30), 50: (10, 25, 40, 60)}
OFFSETS = sorted({0, *SPANS, *(target for targets in SPANS.values() for target in targets)})


def prepare(root, odometry, split_dir, stride):
    split_paths = {name: split_dir / f'{name}.json' for name in ('train', 'val', 'test')}
    records = {name: path.read_bytes() for name, path in split_paths.items()}
    splits = {name: set(json.loads(contents)['sequences']) for name, contents in records.items()}
    excluded = splits['val'] | splits['test']
    if splits['train'] & excluded:
        raise ValueError('Training sequence overlaps validation or test')
    excluded_drives = {name.rsplit('_', 1)[0] for name in excluded}
    trajectories = {}
    available = {}
    missing = []
    for name in sorted(splits['train']):
        drive_name = name.rsplit('_', 1)[0]
        drive = odometry / drive_name
        bag = drive / 'lidar_imu.bag'
        if drive_name in excluded_drives or not bag.is_file() or not (drive / 'cam_to_lidar.yaml').is_file():
            missing.append(name)
            continue
        if drive_name not in trajectories:
            times, poses, _, _ = pose_trajectory(bag)
            trajectories[drive_name] = times, poses
        with closing(DSECSequence(root, name, window_us=50000, monocular=True)) as sequence:
            eligible = set(sequence.indices)
            candidates = []
            for start in sorted(eligible):
                end = start + OFFSETS[-1]
                if start % stride or end >= len(sequence.times):
                    continue
                if any(start + offset not in eligible for offset in SPANS):
                    continue
                if np.max(np.diff(sequence.times[start:end + 1])) > 150000:
                    continue
                if any(not (sequence.root / 'images/left/rectified' / f'{start + offset:06}.png').is_file()
                       for offset in OFFSETS):
                    continue
                candidates.append([start + offset for offset in OFFSETS])
            aligned = align_windows(root, name, candidates, drive, *trajectories[drive_name])
            print(name, len(aligned), '/', len(candidates), 'matched anchors', flush=True)
            if aligned:
                available[name] = dict(candidates=len(candidates), anchors=aligned)
    if not available:
        raise ValueError('No training anchors support the matched source spans')
    return dict(reference='DSEC Velodyne KISS-ICP, rectified event and RGB cameras',
                split='train', split_sha256={name: sha256(contents).hexdigest() for name, contents in records.items()},
                event_window_us=50000, anchor_stride_frames=stride, frame_offsets=OFFSETS,
                source_span_to_targets=SPANS, sequences=available, excluded_sequences=sorted(excluded),
                train_sequences_without_disjoint_odometry=missing)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'odometry', 'split_dir', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--stride', type=int, default=5)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error('Stride must be positive')
    if args.output.exists():
        parser.error('Output already exists')
    report = prepare(args.root, args.odometry, args.split_dir, args.stride)
    temporary = args.output.with_suffix('.tmp')
    with temporary.open('x') as stream:
        json.dump(report, stream, separators=(',', ':'), allow_nan=False)
        stream.write('\n')
    temporary.rename(args.output)
